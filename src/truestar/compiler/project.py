"""The opt in projection mode of the compiled executor's verification (docs/GEMM_VERIFY.md).

``TRUESTAR_VERIFY=first+project`` (or ``verify="project"`` on a compiled program) keeps every check
of the default first call and changes two things:

1. At the first call, a region that is one large contraction (matmul, linear, conv2d with groups 1,
   at least ``gemmproject.MIN_WORK`` products) runs its kernel with the kernel's own first launch
   check held back, then the projection prefilter (kernel/gemmproject.py) judges it against the
   stricter of the kernel and region bars. Accepted: the held back kernel check is marked done and
   the float64 region reference is not run. Not accepted (deferred): the step runs again with its
   kernel check and the full region check, exactly as by default. Every other step, and the end
   to end check, is unchanged.
2. Every later call checks every eligible contraction with the projection fault check, which
   raises TS2130 only when the residual proves an element outside every correct evaluation's
   rounding bound, and compares a digest of each value recomputed under ``recompute=`` with the
   digest of the stored value (TS2131).

The default (``TRUESTAR_VERIFY`` unset or ``first``) never enters this module.
"""

from __future__ import annotations

import math
import os
import time
from typing import Any, Dict, Optional, Tuple

import torch

from ..kernel import gemmproject as GP
from .runtime import ProgramMismatchError

PROJECT_VALUES = ("project", "first+project")
_OPS = ("matmul", "linear", "conv2d")


def requested(override: Optional[str] = None) -> bool:
    """True when the projection mode is on: ``override`` (a compiled program's ``verify=``) is
    ``project`` or ``first+project``, or, without an override, TRUESTAR_VERIFY is one of them.

    Args:
        override: the program's verify argument, or None to read TRUESTAR_VERIFY.
    """
    v = override if override is not None else os.environ.get("TRUESTAR_VERIFY", "")
    return str(v).strip().lower() in PROJECT_VALUES


class ProjectionFaultError(ProgramMismatchError):
    """TS2130: a later call projection check proved an element of a contraction's output wrong.
    The result was not returned. ``excess`` is the residual over its correct evaluation bound."""
    code = "TS2130"
    excess = math.nan


class RecomputeDigestError(ProjectionFaultError):
    """TS2131: a value recomputed on a later call has another digest than the stored one."""
    code = "TS2131"


def _raise(code: str, message: str, plan, op: str, value: str, excess: float = math.nan):
    from ..code_fixes import FIXES
    cls = ProjectionFaultError if code == "TS2130" else RecomputeDigestError
    err = cls(message, program=plan.program_name, region=plan.path, op=op, value=value, error=excess,
              tolerance=1.0 if code == "TS2130" else 0.0, stage="projection" if code == "TS2130" else "recompute",
              hint=f"fix ({code}): {FIXES[code]}")
    err.excess = excess
    raise err


def _spec(step):
    """(node, out slot, kind) when the step's region is one contraction the projection covers, else
    None; cached on the step."""
    sp = step.__dict__.get("_proj_spec", 0)
    if sp != 0:
        return sp
    from .runtime import GroupCheck
    sp = None
    chk = step.check
    if type(chk) is GroupCheck and len(chk.nodes) == 1 and len(chk.outs) == 1:
        node = chk.nodes[0]
        v, kind, slot = chk.outs[0]
        if node.op in _OPS and kind == "f" and slot is not None and v is node.outputs[0]:
            sp = (node, slot)
    step.__dict__["_proj_spec"] = sp
    return sp


def _operands(step, env, node):
    ext = {id(v): (slot, const) for v, _, slot, const in step.check.ext}
    ins = []
    for x in node.inputs:
        if x is None:
            ins.append(None)
            continue
        got = ext.get(id(x))
        if got is None:
            return None
        slot, const = got
        t = const if const is not None else env[slot]
        if not isinstance(t, torch.Tensor):
            return None
        ins.append(t)
    return ins


def contraction_of(step, env) -> Optional[GP.Contraction]:
    """The step's contraction as it ran (its inputs and its output from ``env``), or None.

    Args:
        step: a plan step.
        env: the plan's value slots after the step ran.
    """
    sp = _spec(step)
    if sp is None:
        return None
    node, slot = sp
    ins = _operands(step, env, node)
    out = env[slot]
    if ins is None or not isinstance(out, torch.Tensor):
        return None
    return GP.contraction(node.op, ins, out, node.attrs)


def _stats(rt) -> Dict[str, Any]:
    st = rt.stats.get("projection")
    if st is None:
        st = rt.stats["projection"] = {"accepted": 0, "deferred": 0, "later_checks": 0, "unjudged": 0,
                                       "digests": 0, "seconds": 0.0, "reasons": []}
    return st


def _bar(step, con, node, opts) -> Tuple[float, float]:
    """(tol, floor): the stricter of the region bar and the kernel layer's bar for this output."""
    from ..kernel import verify as KV
    v = step.check.outs[0][0]
    region = step.check.tols.get(id(v), step.check.tol)
    dts = [t.dtype for t in (getattr(con, "A", None), getattr(con, "B", None), getattr(con, "C", None),
                             getattr(con, "x", None), getattr(con, "w", None)) if t is not None]
    names = {torch.float64: "float64", torch.float32: "float32", torch.float16: "float16",
             torch.bfloat16: "bfloat16"}
    order = ["float64", "float32", "bfloat16", "float16"]
    precs = [names.get(d, "float32") for d in dts] + [str(opts.dtype)]
    prec = max((p for p in precs if p in KV.BASE_TOL), key=lambda p: (KV.BASE_TOL[p], order.index(p)))
    base = KV.BASE_TOL[prec]
    if prec == "float32" and opts.allow_tf32 and opts.device == "cuda":
        base = KV.TF32_TOL
    kernel = base * max(1.0, math.log2(max(con.K, 1)) / 4.0)
    return min(float(region), kernel), min(KV.FLOOR_REDUCE, KV.FLOOR_DEFAULT)


def first_call(plan, step, env, rt) -> bool:
    """Run ``step`` on a verified call under the projection mode. True: it ran and was verified
    (by the prefilter, or after deferring by the default kernel and region checks); False: not a
    contraction this mode covers (nothing ran, the caller runs it as by default).

    Args:
        plan: the plan running the step.
        step: the step.
        env: the plan's value slots.
        rt: the call's Runtime.
    """
    sp = _spec(step)
    if sp is None:
        return False
    from .. import kernel as K
    outer = getattr(K.compiler._tls, "collect", None)
    with K.collect_checks(defer=True) as col:
        step.run(env, rt)
    if outer is not None:
        outer.seen |= col.seen
    st = _stats(rt)
    con = contraction_of(step, env)
    verdict = None
    t0 = time.perf_counter()
    if con is not None and GP.work(con) >= GP.MIN_WORK:
        tol, floor = _bar(step, con, sp[0], plan.opts)
        try:
            verdict = GP.prefilter(con, tol, floor)
        except Exception as exc:  # noqa: BLE001 (a crash of the prefilter defers; the full check decides)
            from .runtime import _verifier_fault
            _verifier_fault(f"the projection prefilter of %{sp[0].output.name}", exc)
            verdict = None
    st["seconds"] += time.perf_counter() - t0
    if verdict is not None and verdict.accepted:
        col.accept()
        st["accepted"] += 1
        rt.stats["checks"] += 1
        step.projected = {"accepted": True, "ratio": verdict.ratio, "miss": verdict.miss}
        return True
    if verdict is not None:
        st["deferred"] += 1
        if len(st["reasons"]) < 16:
            st["reasons"].append(f"%{sp[0].output.name}: {verdict.reason}")
    # deferred (or too small): the default checks, from the kernel's own first launch check on
    step.run(env, rt)
    step.check.run(plan, step, env, rt)
    step.projected = {"accepted": False, "reason": verdict.reason if verdict is not None else "small"}
    return True


def _units(con, opts) -> Tuple[float, float]:
    dts = [t.dtype for t in (getattr(con, "A", None), getattr(con, "B", None), getattr(con, "C", None),
                             getattr(con, "x", None), getattr(con, "w", None)) if t is not None]
    dts.append(opts.torch_dtype)
    u = max(GP.UNIT.get(d, GP.UNIT[torch.float32]) for d in dts)
    # TF32 unknown (None) counts as on: the larger bound, so a correct TF32 kernel never fails the check
    tf32 = opts.allow_tf32 is None or bool(opts.allow_tf32)
    u_in = GP.TF32_UNIT if (tf32 and opts.device == "cuda" and u <= GP.UNIT[torch.float32]) else 0.0
    return u, u_in


def later_call(plan, step, env, rt) -> None:
    """The projection fault check of one step on a call that is not verified; raises TS2130 when the
    residual proves an element outside every correct evaluation's rounding bound. conv2d is not
    checked here: an algorithm such as Winograd or an FFT has no rounding bound of this form.

    Args:
        plan: the plan running the step.
        step: the step that just ran.
        env: the plan's value slots.
        rt: the call's Runtime.
    """
    sp = _spec(step)
    if sp is None or sp[0].op == "conv2d":
        return
    con = contraction_of(step, env)
    if con is None:
        return
    st = _stats(rt)
    t0 = time.perf_counter()
    u, u_in = _units(con, plan.opts)
    v = GP.fault_check(con, u, u_in)
    st["seconds"] += time.perf_counter() - t0
    st["later_checks"] += 1
    if not v.judged:
        st["unjudged"] += 1
        return
    if v.ok:
        return
    node = sp[0]
    src = f" ({node.source})" if getattr(node, "source", None) else ""
    _raise("TS2130",
        f"[TS2130] compiled program {plan.program_name!r} on {plan.opts.device}: the later call projection check "
        f"of {node.op} %{node.output.name}{src} failed. A residual C r - A (B r) is {v.excess:.3g}x the largest any "
        f"correct {plan.opts.dtype} evaluation summing in any order can leave (c_w = {v.c_w:.3g} times |A| |B| |r|, "
        f"docs/GEMM_VERIFY.md), so some element of this call's output is wrong. The result was not returned.",
        plan, op=node.op, value=node.output.name, excess=v.excess)


def digest(t) -> Optional[Tuple[int, int, Tuple[int, ...], str]]:
    """A digest of a tensor's bits: (sum of its words, sum of its words times their positions plus
    one, both wrapping modulo 2**64, the shape, the dtype). A change of a single word always changes
    the first sum; several changes leave both sums equal only when they cancel in both.

    Args:
        t: a tensor, or anything else (None: no digest).
    """
    if not isinstance(t, torch.Tensor):
        return None
    x = t.detach().contiguous()
    if x.is_floating_point() or x.dtype == torch.bool:
        size = x.element_size()
        x = x.view({8: torch.int64, 4: torch.int32, 2: torch.int16, 1: torch.int8}[size])
    w = x.reshape(-1).to(torch.int64)
    pos = torch.arange(1, w.numel() + 1, dtype=torch.int64, device=w.device)
    return int(w.sum()), int((w * pos).sum()), tuple(t.shape), str(t.dtype)


def recompute_digest_check(plan, step, slots, env, digests, rt) -> None:
    """A later call's recompute check: each recomputed value must have the digest of the value it
    replaces (TS2131).

    Args:
        plan: the plan.
        step: the recompute step.
        slots: the recomputed slots.
        env: the plan's value slots.
        digests: slot -> the stored value's digest.
        rt: the call's Runtime.
    """
    st = _stats(rt)
    for s in slots:
        want = digests.pop(s, None)
        if want is None:
            continue
        st["digests"] += 1
        got = digest(env[s])
        if got == want:
            continue
        node = step.nodes[-1] if step.nodes else None
        name = node.output.name if node is not None else str(s)
        _raise("TS2131",
            f"[TS2131] compiled program {plan.program_name!r} on {plan.opts.device}: the recomputed value "
            f"%{name} ({node.op if node is not None else 'recompute'}) has another digest than the stored value "
            f"it replaces on a later call. Recomputing runs the same kernel on the same inputs, so the bits must "
            f"be equal. The result was not returned.", plan, op=node.op if node is not None else "", value=name)


def run_later(plan, env, rt, own: bool):
    """The unchecked step loop of Plan._run with the projection checks of a later call: the fault
    check after every eligible contraction and the recompute digests. Steps that write over an
    input in place are run as by default and not checked (their operands are gone).

    Args:
        plan: the plan.
        env: its value slots, inputs bound.
        rt: the call's Runtime.
        own: the caller handed the inputs over.
    """
    from .runtime import KernelMismatchError, _inplace_input
    sched = plan.schedule
    digests: Dict[int, Any] = {}
    cur = None
    try:
        for i, (cur, frees, ip, ipd, dfirst) in enumerate(plan._ops):
            for s in sched.stash.get(i, ()):
                if env[s] is not None:
                    digests[s] = digest(env[s])
            j = -1 if (ip.__class__ is int and ip < 0 and ipd < 0) else \
                _inplace_input(cur, ip, ipd, own, rt.update, env, dfirst)
            if j.__class__ is tuple or j >= 0:
                cur.run_into(env, rt, j)
            else:
                cur.run(env, rt)
                if cur.check is not None:
                    later_call(plan, cur, env, rt)
            for s in sched.stash.get(i, ()):
                if s not in digests and env[s] is not None:
                    digests[s] = digest(env[s])
            recompute = sched.recompute_slots.get(i)
            if recompute:
                recompute_digest_check(plan, cur, recompute, env, digests, rt)
            for s in frees:
                env[s] = None
    except KernelMismatchError as e:
        raise plan.kernel_mismatch(cur, e, env, rt) from e
    return [env[s] for s in plan.out_slots]


def summary(stats_list) -> Dict[str, Any]:
    """The projection counters of a compiled program, summed over its bound signatures.

    Args:
        stats_list: the ``rt.stats`` dicts of the program's runtimes.
    """
    out = {"accepted": 0, "deferred": 0, "later_checks": 0, "unjudged": 0, "digests": 0, "seconds": 0.0,
           "reasons": []}
    for st in stats_list:
        p = st.get("projection")
        if not p:
            continue
        for k in ("accepted", "deferred", "later_checks", "unjudged", "digests", "seconds"):
            out[k] += p[k]
        out["reasons"].extend(p["reasons"])
    return out
