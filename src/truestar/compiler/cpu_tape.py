"""CPU tapes: the ordinary (verified, unchecked) call of a CPU plan replayed from a list made once
per input signature, the CPU counterpart of the automatic CUDA graphs.

A CPU plan's step loop paid, per numba kernel launch, for a signature tuple, a dict lookup, the
mode tests, ``Tensor.numpy()`` of every argument, new output arrays and ``torch.from_numpy`` (about
10 us on a 2 thread decode step, where the kernels themselves run 1 to 4 us). A tape keeps, per
kernel step, the numba kernel, the numpy arrays it reads and its output arrays, all found once:

* an intermediate value a kernel writes has one buffer for the life of the tape (the step writes
  every element of it on every call, as it writes a new array on an ordinary call);
* a value of the caller's inputs, or one a torch side step (layout, index, create) makes, is read
  as ``Tensor.numpy()`` of the value of this call;
* a program output gets a new array on every call, as on an ordinary call; an output that shares
  memory with a kept buffer (a view of an intermediate) is copied before it is returned;
* a layout step whose inputs are all such values and whose result views a kept buffer gives the
  same view on every call: it is kept, not run again;
* an ``index_copy`` (the KV cache write of a decode step) whose result is an intermediate writes a
  buffer of the tape: its input (a select of the caller's cache, read as a numpy view when nothing
  else reads that select) is copied in, then the new rows are written over it in place. The
  out of place ``index_copy`` is that same copy and those same writes (indices are checked unique,
  through the same check as the ordinary step), so the result has the same bits, and the input,
  the caller's cache, is only read;
* a read (``index``, ``index_select``) that Truestar's numba gather kernel runs launches that kernel
  with the plan and launch parameters found once (an intermediate result in a buffer of the tape),
  and records its index check flag on every call as the ordinary step does;
* a kernel with several outputs (MultiKernelStep: a training step's fused optimizer update) is
  launched the same way, each output a kept buffer or, for a program output, a new array on every
  call; a scalar input of a kernel (shape ()) is passed as its one element view, as ``Step.run``
  passes it, and a scalar result is given shape () as ``Step.run`` gives it;
* every other step runs as it does in the ordinary loop (``Step.run``), in the same order;
* a training step's non finite flag (``Plan.finite_flag``, set by ``truestar.fit`` for the flag of
  ``train.optim.monitor``) and the kernels only it reads run after the other steps, and only when
  the loss or the norm is not finite: when both are, the flag is False (:func:`_flag_cone`);
* a plan constant (a weight) a kernel reads is passed as its numpy view found once, while it is
  the same tensor with the same storage address, shape, strides and dtype (checked at the start
  of every replay; a call where one is not replays the steps as recorded, reading every constant
  as ``Tensor.numpy()``), and the kept views are put in their slots before the first step: the same
  arrays reach the same kernels in the same order (:func:`_lean_ops`).

Region checks run only on checked calls, which never replay a tape. A tape's kept buffers serve one
call at a time: a call from another thread that finds the tape in use runs the ordinary loop.

The same kernels run on the same values in the same order, so the outputs are the ordinary call's
bit for bit; the tape is checked once: the call that makes it runs the ordinary loop first and the
tape after it, and keeps the tape only if every output is bitwise equal (else that signature stays
on the ordinary loop, with the reason in ``Plan.tape_refusals``). A tape is made on the second
unchecked call of a signature. Plans with steps whose result is not a function of the call's
inputs alone (random ops, host steps, branches and loops, library calls, recompute, offload) or
calls that write their inputs (donation, ``update``) never take one. ``ENABLED = False`` turns
tapes off (a measurement hook)."""

from __future__ import annotations

import math
import sys
from bisect import bisect_right
from typing import Any, Dict, List, Optional

import numpy as np
import torch

TAPES_MAX = 8                 # signatures with a tape per plan
KEEP_BYTES = 256 << 20        # kept intermediate buffers per tape at most (else no tape)
ENABLED = True                # False: every call runs the step loop (to time against; same bits)

_PLAIN = ("KernelStep", "MultiKernelStep", "ImplStep", "IndexStep", "CreateStep", "DimScalarStep", "IntStep", "AdapterStep")


def enabled() -> bool:
    """Whether CPU tapes are on (ENABLED, default True)."""
    return ENABLED


def plan_reason(plan) -> Optional[str]:
    """Why a plan never takes a tape, or None."""
    for st in plan.steps:
        name = type(st).__name__
        if name not in _PLAIN:
            return f"step {st.name} ({name})"
    return None


class Tape:
    """The recorded steps of one input signature: (0, step) runs a step, (1, entry, argument specs,
    output spec, symbols, slot) launches a numba kernel, (2, slot, view) puts a kept view, (3, step,
    dim, buffer) runs an ``index_copy`` into a kept buffer, (4, step, ...) launches a gather kernel
    (:func:`_gather_op`), (7, entry, argument specs, per output (slot, kept array or None, its tensor
    or its (shape, dtype, has axes)), symbols) launches a kernel with several outputs, (11, None,
    flat input arrays, ...) copies a ``cat`` of kept buffers end to end (:func:`_flat_cat_op`). ``lean``
    holds the same ops as replayed while the constants hold, with (8, ...) and (9, ...) for kernel
    launches whose arguments are all arrays found once (:func:`_lean_ops`)."""

    __slots__ = ("ops", "kept", "spans", "starts", "lock", "serial", "lean", "preset", "consts", "cone", "cfast")

    def __init__(self):
        import threading
        self.lock = threading.Lock()         # one replay at a time (the kept buffers are shared)
        self.ops: List[tuple] = []
        self.kept: List[np.ndarray] = []     # buffers that live with the tape
        self.spans: List[tuple] = []         # their address ranges, sorted
        self.starts: List[int] = []          # the first address of each span
        self.serial: List[str] = []          # kernel steps launched in their serial form
        self.lean: Optional[List[tuple]] = None   # the ops as replayed while the constants hold (_lean_ops)
        self.preset: List[tuple] = []        # (slot, value) of every op (2, ...): put before the others
        self.consts: List[tuple] = []        # (slot, tensor, address, shape, strides, dtype) read as arrays
        # [slot, tensor, address, version or None, its consts entry] per constant (consts_hold's fast test)
        self.cfast: List[list] = []
        # (lean ops, finite slots, flag result slot, flag bool slot, result dtype) of a deferred flag
        # (:func:`_flag_cone`); its ops are not in ``lean``
        self.cone: Optional[tuple] = None


def _lean(st, env):
    """(the kernel step's lean numba plan, the positions of its scalar inputs) when the step
    launches on its lean path on this call (a verified signature, no compiled in checks, plain
    tensors), else None. The signature is the one of the arguments ``Step.run`` passes: a scalar
    input as its one element view."""
    from ..kernel import compiler as KC
    ck = st.ck
    if st.chk_view is not None or getattr(ck, "art", None) is None or ck.art.backend != "numba" \
            or not (KC._LEAN[0] and KC._CPU_LEAN[0]) or len(st.in_slots) != len(ck._in_names):
        return None
    args = [env[s] for s in st.in_slots]
    T = torch.Tensor
    if any(type(v) is not T for v in args):
        return None
    scal = frozenset(st.scalar_ins)
    if any(v.dim() == 0 for i, v in enumerate(args) if i not in scal):
        return None
    for i in scal:
        args[i] = args[i].reshape(1)
    sig = tuple([(v.shape, v.stride(), v.dtype, v.device) for v in args])
    L = ck._fast.get(sig)
    if L is None or not L.verified:
        return None
    if L.cpu_lean is None:
        L.cpu_lean = ck._cpu_lean_plan(L)
    plan = L.cpu_lean
    if not plan:
        return None
    return plan, scal


def _in_specs(st, env, pos, scal, kept_ids):
    """Per kernel argument: a kept buffer's array (a scalar input as its one element view), the
    slot (read as ``Tensor.numpy()`` on every call), or (slot,) for a scalar input read on every
    call and viewed as one element (:func:`_arrays`)."""
    specs = []
    for i in pos:
        s = st.in_slots[i]
        a = kept_ids.get(id(env[s]))
        if i in scal:
            specs.append(a.reshape(1) if a is not None else (s,))
        else:
            specs.append(a if a is not None else s)
    return specs


def _arrays(specs, env):
    """The kernel's input arrays of this call from the specs of :func:`_in_specs`."""
    return [s if s.__class__ is np.ndarray else
            (_np(env[s]) if s.__class__ is int else _np(env[s[0]]).reshape(1)) for s in specs]


def _kernel_entry(st, env, rt, out_slots, tape: Tape, kept_ids: Dict[int, np.ndarray]):
    """(kernel, argument specs, output specs, symbols) of a numba kernel step on its lean path, or
    None when the step is not one (it then runs as a plain step)."""
    if type(st).__name__ != "KernelStep":
        return None
    if st.true_slot is not None and (st.true_slot in out_slots or st.out in out_slots):
        return None
    got = _lean(st, env)
    if got is None:
        return None
    (pos, outs, syms, kern, _), scal = got
    if len(st.ck.kernel.outputs) != 1:
        return None
    specs = _in_specs(st, env, pos, scal, kept_ids)
    shape, dt, axes = outs[0]
    if st.scalar:      # a scalar result: the kernel writes one unit axis, the step gives shape ()
        if st.true_slot is not None or shape != (1,):
            return None
        axes = False
    if st.true_slot is not None and not axes:
        return None
    if st.out in out_slots:
        ospec = (None, shape, dt, axes)
    else:
        arr = np.empty(shape, dtype=dt)
        t = torch.from_numpy(arr if axes else arr.reshape(()))
        tape.kept.append(arr)
        ospec = (arr, t)
    return kern, specs, ospec, syms


def _flag_entry(st, env, kept_ids: Dict[int, np.ndarray]):
    """(kernel, argument specs, numpy dtype, symbols) of a numba kernel with one scalar result whose
    bool (result != 0, ``true_slot``) the step also gives, on its lean path: the monitor's non
    finite flag of a training step, a program output (``_kernel_entry`` takes such a kernel only
    when neither value is one). None otherwise."""
    if type(st).__name__ != "KernelStep" or not st.scalar or st.true_slot is None:
        return None
    got = _lean(st, env)
    if got is None:
        return None
    (pos, outs, syms, kern, _), scal = got
    if len(st.ck.kernel.outputs) != 1 or outs[0][0] != (1,):
        return None
    return kern, _in_specs(st, env, pos, scal, kept_ids), outs[0][1], syms


def _multi_entry(st, env, out_slots, kept_ids: Dict[int, np.ndarray]):
    """(kernel, argument specs, per output (slot, shape, numpy dtype, has axes, kept), symbols) of
    a numba kernel with several outputs (MultiKernelStep) on its lean path, or None (it then runs
    as a plain step). The kept buffers are made by :func:`build`."""
    if type(st).__name__ != "MultiKernelStep":
        return None
    got = _lean(st, env)
    if got is None:
        return None
    (pos, outs, syms, kern, _), scal = got
    names = [o.name for o in st.ck.kernel.outputs]
    if len(outs) != len(st.outs) or names != list(st.out_names) or len(set(st.outs)) != len(st.outs):
        return None
    specs = _in_specs(st, env, pos, scal, kept_ids)
    return kern, specs, [(s, shape, dt, axes, s not in out_slots) for s, (shape, dt, axes) in zip(st.outs, outs)], syms


def build(plan, env: List[Any], rt) -> Tape:
    """Run the plan's steps once on ``env`` while making the tape (the outputs are in ``env``)."""
    tape = Tape()
    out_slots = frozenset(plan.out_slots)
    kept_ids: Dict[int, np.ndarray] = {}
    ins = frozenset(plan.in_slots)
    # values that are the same tensor object on every replay: kept buffers, views of them, and the
    # plan's constants
    stable = {id(v) for i, v in enumerate(env) if isinstance(v, torch.Tensor) and i not in ins}
    spans: List[tuple] = []
    consts = set()           # ids of values that are the same on every call: CreateStep results and
    casts: Dict[tuple, torch.Tensor] = {}     # what is made from them; kept bool casts by source
    reads = _reads(plan)
    total = 0

    def keep(t, arr, span=None):
        nonlocal total
        total += arr.nbytes
        if total > KEEP_BYTES:
            raise _TooBig(total)
        tape.kept.append(arr)
        stable.add(id(t))
        try:
            kept_ids[id(t)] = _np(t)
        except (RuntimeError, TypeError):
            pass
        spans.append(span or (arr.ctypes.data, arr.ctypes.data + max(arr.nbytes, 1)))

    for st in plan.steps:
        e = _kernel_entry(st, env, rt, out_slots, tape, kept_ids)
        fl = _flag_entry(st, env, kept_ids) if e is None else None
        if fl is not None:
            # a new result array on every call (it may be a program output), as KernelStep.run
            kern, specs, dt, syms = fl
            arrays = _arrays(specs, env)
            arr = np.empty((1,), dtype=dt)
            kern(*arrays, arr, *syms)
            env[st.out] = t = torch.from_numpy(arr.reshape(()))
            env[st.true_slot] = t != 0
            tape.ops.append((10, _entry(kern, [*arrays, arr, *syms]), specs, dt, syms, st.out, st.true_slot))
            continue
        m = _multi_entry(st, env, out_slots, kept_ids) if e is None else None
        if m is not None:
            kern, specs, oss, syms = m
            arrays = _arrays(specs, env)
            res, ospecs = [], []
            for slot, shape, dt, axes, kept in oss:
                arr = np.empty(shape, dtype=dt)
                t = torch.from_numpy(arr if axes else arr.reshape(()))
                res.append(arr)
                if kept:          # an intermediate: one buffer for the life of the tape
                    total += arr.nbytes
                    if total > KEEP_BYTES:
                        raise _TooBig(total)
                    tape.kept.append(arr)
                    kept_ids[id(t)] = arr
                    stable.add(id(t))
                    spans.append((arr.ctypes.data, arr.ctypes.data + max(arr.nbytes, 1)))
                    ospecs.append((slot, arr, t))
                else:             # a program output: a new array on every call
                    ospecs.append((slot, None, (shape, dt, axes)))
                env[slot] = t
            kern(*arrays, *res, *syms)
            k2 = _serial_if_faster(st.ck, kern, arrays, res, syms)
            if k2 is not kern:
                tape.serial.append(st.name)
                kern = k2
            tape.ops.append((7, _entry(kern, [*arrays, *res, *syms]), specs, tuple(ospecs), syms))
            continue
        if e is None and _gather_step(st):
            st.run(env, rt)
            g = _gather_op(st, env, rt, out_slots, stable)
            if g is None:
                tape.ops.append((0, st))
                continue
            tape.ops.append(g)
            if g[7] is not None:
                env[st.out] = g[6]
                keep(g[6], g[7])
            continue
        if e is None and _copy_step(st, out_slots):
            st.run(env, rt)
            buf = _copy_buffer(st, env, rt)
            if buf is not None:
                op = _copy_op(st, st.attrs["dim"] % buf.dim(), buf, env, rt, stable)
                sel = _fold_select(tape, st, env, reads)
                if sel is not None:
                    op = op[:9] + (sel,)
                tape.ops.append(op)
                env[st.out] = buf
                keep(buf, buf.numpy())
            else:
                tape.ops.append((0, st))
            continue
        if e is None and _const_step(st, env, consts, out_slots):
            st.run(env, rt)
            o = st.dst if type(st).__name__ == "AdapterStep" else st.out
            v = env[o]
            if isinstance(v, torch.Tensor) and v.device.type == "cpu" and v.numel() and not v.requires_grad:
                # the same value on every call (its inputs are): kept, not made again
                tape.ops.append((2, o, v))
                consts.add(id(v))
                us = v.untyped_storage()
                keep(v, np.empty(0, np.uint8), (us.data_ptr(), us.data_ptr() + max(us.nbytes(), 1)))
            else:
                tape.ops.append((0, st))
            continue
        if e is None and _bool_cast(st, env, stable, spans, out_slots):
            st.run(env, rt)
            src, v = env[st.src], env[st.dst]
            k = (src.untyped_storage().data_ptr(), src.storage_offset(), tuple(src.shape), src.stride(), v.dtype)
            hit = casts.get(k)
            if hit is not None and hit.shape == v.shape and hit.stride() == v.stride() and torch.equal(hit, v):
                tape.ops.append((2, st.dst, hit))      # the same cast of the same bytes: its buffer
                env[st.dst] = hit
                continue
            casts[k] = v
            tape.ops.append((6, st.src, st.dst, _np(src), _np(v), v))
            keep(v, _np(v))
            continue
        if e is None:
            tape.ops.append((0, st))
            st.run(env, rt)
            v = _stable_view(st, env, out_slots, stable, spans)
            if v is not None:          # a layout step over kept buffers: the same view every call
                tape.ops[-1] = (2, st.out, v)
                stable.add(id(v))
                try:
                    kept_ids[id(v)] = _np(v)
                except (RuntimeError, TypeError):
                    pass
            continue
        kern, specs, ospec, syms = e
        arrays = _arrays(specs, env)
        if ospec[0] is None:
            _, shape, dt, axes = ospec
            arr = np.empty(shape, dtype=dt)
            kern(*arrays, arr, *syms)
            env[st.out] = torch.from_numpy(arr if axes else arr.reshape(()))
        else:
            arr, t = ospec
            total += arr.nbytes
            if total > KEEP_BYTES:
                raise _TooBig(total)
            kern(*arrays, arr, *syms)
            env[st.out] = t
            kept_ids[id(t)] = arr
            stable.add(id(t))
            spans.append((arr.ctypes.data, arr.ctypes.data + max(arr.nbytes, 1)))
        k2 = _serial_if_faster(st.ck, kern, arrays, [arr], syms)
        if k2 is not kern:
            tape.serial.append(st.name)
            kern = k2
        if st.true_slot is not None:   # the kernel's bool result (out != 0) in a kept buffer too
            tb = np.empty(arr.shape, dtype=np.bool_)
            np.not_equal(arr, 0, out=tb)
            tt = torch.from_numpy(tb)
            if not torch.equal(tt, env[st.out] != 0):
                raise RuntimeError("[TS1829] the kept bool result of a kernel differs")
            env[st.true_slot] = tt
            keep(tt, tb)
            tape.ops.append((5, _entry(kern, [*arrays, arr, *syms]), specs, ospec, syms, st.out, st.true_slot, arr, tb, tt))
            continue
        fc = _flat_cat_op(st, specs, arrays, arr, ospec)
        if fc is not None:
            tape.ops.append(fc)
            continue
        tape.ops.append((1, _entry(kern, [*arrays, arr, *syms]), specs, ospec, syms, st.out))
    tape.spans = sorted(set(spans))
    tape.starts = [lo for lo, _ in tape.spans]
    _lean_ops(tape, plan, _flag_cone(tape, plan, env))
    return tape


def _step_reads(st) -> Optional[List[int]]:
    """The slots a plan step reads (as :func:`_reads` counts them), or None for a step kind it
    does not know."""
    name = type(st).__name__
    if name == "AdapterStep":
        return [st.src]
    if name == "DimScalarStep":
        return []
    if name in ("KernelStep", "MultiKernelStep", "ImplStep", "IndexStep", "CreateStep", "IntStep"):
        got = [s for s in st.in_slots if s is not None]
        if name == "IndexStep" and st.lse_slot is not None:
            got.append(st.lse_slot)
        return got
    return None


def _step_writes(st) -> List[int]:
    """The slots a plan step writes (as :func:`_written` collects them)."""
    got = []
    for name in ("out", "dst", "true_slot", "lse_slot"):
        s = getattr(st, name, None)
        if s.__class__ is int:
            got.append(s)
    for s in getattr(st, "outs", None) or ():
        if s.__class__ is int:
            got.append(s)
        elif s.__class__ is tuple:
            got.extend(x for x in s if x.__class__ is int)
    return list(dict.fromkeys(got))


def _flag_cone(tape: Tape, plan, env: List[Any]) -> Optional[tuple]:
    """(op indices, finite slots, flag op index) of the deferred flag of ``plan.finite_flag``, or None.

    ``plan.finite_flag = (f, (i, ...))`` (set by ``truestar.fit`` for a step whose non finite flag
    comes from ``train.optim.monitor``) states: when outputs i, ... are finite scalars, output f is
    False. The monitor's flag is True exactly when the loss or an entry of a gradient is not finite,
    and the reported norm is the square root of a sum of the squares of every entry of the same
    gradients (each square rounded, then added; every term is at least 0): a finite norm has finite
    terms, so every entry is finite (an infinite or NaN entry gives an infinite or NaN square), and
    with a finite loss the flag is False. A finite entry whose square overflows gives an infinite
    norm, and then the flag is computed.

    The cone is the kernel steps whose results only the flag reads: the flag's own kernel (one bool
    result, op 10) and, repeatedly, every kernel step (op 1) whose results are read only by steps of
    the cone and are no program output (a gradient's row flags). A replay runs the other ops first,
    in their order, then reads the finite outputs: all finite, the flag is the kernel's result for
    False (a float 0.0 and its bool), else the cone's ops run, in their order. Their inputs hold the
    same values then: every op after the cone's earliest one, the cone's excepted, launches a kernel
    into buffers of its own (ops 1, 2, 5, 7, 10), and a tape frees no slot."""
    spec = getattr(plan, "finite_flag", None)
    if spec is None or len(tape.ops) != len(plan.steps):
        return None
    fi, fins = spec
    outs = list(plan.out_slots)
    if not (0 <= fi < len(outs)) or not fins or any(not (0 <= j < len(outs)) or j == fi for j in fins):
        return None
    flag = outs[fi]
    reads, writes = [], []
    for st in plan.steps:
        r = _step_reads(st)
        if r is None:
            return None
        reads.append(r)
        writes.append(_step_writes(st))
    writer: Dict[int, int] = {}
    for i, w in enumerate(writes):
        for s in w:
            if writer.get(s, i) != i:
                return None
            writer[s] = i
    readers: Dict[int, set] = {}
    for i, r in enumerate(reads):
        for s in r:
            readers.setdefault(s, set()).add(i)
    f = writer.get(flag)
    if f is None or tape.ops[f][0] != 10 or tape.ops[f][6] != flag or outs.count(flag) != 1 \
            or readers.get(flag) or tape.ops[f][5] in outs or readers.get(tape.ops[f][5]):
        return None
    out_set = set(outs)
    fin_slots = tuple(outs[j] for j in fins)
    for s in fin_slots:
        v = env[s]
        if type(v) is not torch.Tensor or v.dim() != 0 or not v.is_floating_point() or writer.get(s) is None:
            return None
    cone = {f}
    grown = True
    while grown:
        grown = False
        for p in range(len(plan.steps)):
            if p in cone or tape.ops[p][0] != 1 or not writes[p]:
                continue
            if any(w in out_set for w in writes[p]):
                continue
            rs = [readers.get(w, set()) for w in writes[p]]
            if all(r and r <= cone for r in rs):
                cone.add(p)
                grown = True
    first = min(cone)
    for j in range(first, len(tape.ops)):
        if j not in cone and tape.ops[j][0] not in (1, 2, 5, 7, 10, 11):
            return None
    if any(writer[s] in cone for s in fin_slots):
        return None
    return cone, fin_slots, f


def _lean_ops(tape: Tape, plan, cone: Optional[tuple] = None) -> None:
    """The ops a replay runs while the plan's constants are the tensors the tape was made with
    (:func:`consts_hold`), each with the same kernel, arguments and order as ``tape.ops``:

    * an op (2, slot, value) puts the same value on every call, into a slot that no other op writes
      (every value has its own slot): all of them go into ``tape.preset``, put before the first op;
    * a kernel argument that is a plan constant (a weight: a CPU tensor of ``plan.template``, not an
      input) is read as its numpy view, found once, instead of ``Tensor.numpy()`` on every call;
    * a kernel step (1, ...) whose arguments are then all arrays found once, its output a kept
      buffer, becomes (8, entry, all its arguments, out slot, result tensor): one call, no list made;
      with a new output array on every call it becomes (9, entry, input arrays, shape, dtype, has
      axes, symbols, out slot).

    A call whose constants do not hold (a constant replaced, or its tensor given other storage,
    shape, strides or dtype) replays ``tape.ops`` as they were recorded.

    ``cone`` (:func:`_flag_cone`): the lean forms of its ops go into ``tape.cone``, not ``lean``."""
    ins = frozenset(plan.in_slots)
    tmpl = plan.template
    T = torch.Tensor
    consts: Dict[int, np.ndarray] = {}
    written = _written(plan)

    def const(s):
        if s in consts:
            return consts[s]
        t = tmpl[s] if s < len(tmpl) else None
        a = None
        if s not in ins and s not in written and type(t) is T and t.device.type == "cpu":
            try:
                a = _np(t)
            except (RuntimeError, TypeError):
                a = None
            if a is not None:
                c = (s, t, t.data_ptr(), tuple(t.shape), t.stride(), t.dtype)
                tape.consts.append(c)
                tape.cfast.append([s, t, c[2], _version(t), c])
        consts[s] = a
        return a

    def lean_specs(specs):
        res = []
        for sp in specs:
            if sp.__class__ is int:
                a = const(sp)
                res.append(sp if a is None else a)
            elif sp.__class__ is tuple:
                a = const(sp[0])
                res.append(sp if a is None else a.reshape(1))
            else:
                res.append(sp)
        return res

    main: List[tuple] = []
    deferred: List[tuple] = []
    members = cone[0] if cone is not None else ()
    for i, op in enumerate(tape.ops):
        lean = deferred if i in members else main
        k = op[0]
        if k == 2:
            tape.preset.append((op[1], op[2]))
            continue
        if k == 1:
            _, kern, specs, ospec, syms, out = op
            specs = lean_specs(specs)
            if all(sp.__class__ is np.ndarray for sp in specs):
                if ospec[0] is not None:
                    lean.append((8, kern, (*specs, ospec[0], *syms), out, ospec[1]))
                else:
                    _, shape, dt, axes = ospec
                    lean.append((9, kern, tuple(specs), shape, dt, axes, tuple(syms), out))
                continue
            lean.append((1, kern, specs, ospec, syms, out))
            continue
        if k == 5:
            lean.append(op[:2] + (lean_specs(op[2]),) + op[3:])
            continue
        if k in (7, 10):
            lean.append(op[:2] + (lean_specs(op[2]),) + op[3:])
            continue
        lean.append(op)
    tape.lean = main
    if cone is not None:
        f = tape.ops[cone[2]]
        tape.cone = (deferred, cone[1], f[5], f[6], f[3])
    _merge_cat_copies(tape, plan)


MERGE_CAT_COPIES = True      # _merge_cat_copies on (a measurement hook for the bitwise test, not a switch)


def _extent(a: np.ndarray) -> tuple:
    """[first byte, last byte + 1) an array addresses."""
    lo = hi = a.ctypes.data
    for n, s in zip(a.shape, a.strides):
        if n == 0:
            return lo, lo
        if s < 0:
            lo += (n - 1) * s
        else:
            hi += (n - 1) * s
    return lo, hi + a.itemsize


def _merge_cat_copies(tape: Tape, plan) -> None:
    """Fold a ``cat`` of kept ``index_copy`` buffers into the copies: the S7 decode step stacks the
    layers' updated KV caches (``torch.stack`` of ``kc[i].index_copy(...)``, a flat cat, op 11), so
    each cache was written twice per call, by its copy into a kept buffer and again by the cat into
    the new output (the two cats took 27 us of a 0.65 ms step, 2026-12-16). Here the lean ops make
    the cat's output first (op 12, before the first of the copies): each copy writes its segment of
    it, and every lean op that read the kept buffer (a kernel argument array, a stable view of the
    preset) reads the same bytes at the same place of the segment, so every value and every result
    bit is as before; the cat op only hands the output on (op 13). Applied only when every reader of
    the buffers is such an array or view (anything else, or a buffer that is a program output, keeps
    the ops as they are). The ordinary ops (``tape.ops``, run when the constants do not hold) keep the
    buffers."""
    if not MERGE_CAT_COPIES or tape.lean is None:
        return
    lean = tape.lean
    out_slots = set(getattr(plan, "out_slots", ()))
    for ci in range(len(lean)):
        op = lean[ci]
        if op[0] != 11 or op[6] is not None:
            continue
        _, _k, xs, shape, dt, axes, _kept, oslot = op
        group = []
        for x in xs:
            j = next((j for j in range(ci) if lean[j][0] == 3 and lean[j][4].ctypes.data == x.ctypes.data
                      and lean[j][4].nbytes == x.nbytes and lean[j][4].dtype == x.dtype), None)
            if j is None or j in group or lean[j][1].out in out_slots:
                break
            group.append(j)
        if len(group) != len(xs) or not group:
            continue
        spans, offs, o = [], [], 0
        for j in group:
            b = lean[j][4]
            spans.append((b.ctypes.data, b.ctypes.data + b.nbytes))
            offs.append(o)
            o += b.nbytes

        def where(lo, hi):
            """(segment, byte offset in the output) of [lo, hi) inside one buffer, None outside them
            all, False when it overlaps one partly."""
            for k, (a, b) in enumerate(spans):
                if lo < b and hi > a:
                    return (k, offs[k] + lo - a) if (lo >= a and hi <= b) else False
            return None

        def arr_patch(a):
            if a.__class__ is not np.ndarray:
                return None
            return where(*_extent(a))

        def tensor_in(t):
            if not isinstance(t, torch.Tensor) or t.device.type != "cpu":
                return None
            us = t.untyped_storage()
            return where(us.data_ptr(), us.data_ptr() + max(us.nbytes(), 1))

        patches, ok = [], True
        ops_all = [(lean, i) for i in range(len(lean)) if i != ci and i not in group]
        if tape.cone is not None:
            ops_all += [(tape.cone[0], i) for i in range(len(tape.cone[0]))]
        for seq, i in ops_all:
            o = seq[i]
            k = o[0]
            if k == 8 or k == 9:
                args = o[2]
                found = [(p, arr_patch(a)) for p, a in enumerate(args)]
                if any(w is False for _, w in found) or (k == 8 and tensor_in(o[4]) is not None):
                    ok = False
                    break
                found = [(p, w) for p, w in found if w is not None]
                if found:
                    lst = list(args)
                    seq[i] = o[:2] + (lst,) + o[3:]
                    for p, w in found:
                        a = args[p]
                        patches.append((lst, p, w[0], w[1], a.shape, a.strides, a.dtype))
            elif k in (1, 5, 7, 10):
                specs = o[2]
                found = [(p, arr_patch(a)) for p, a in enumerate(specs)]
                outs_in = False
                if k == 1:
                    outs_in = o[3][0] is not None and arr_patch(o[3][0]) is not None
                elif k == 5:
                    outs_in = arr_patch(o[7]) is not None or arr_patch(o[8]) is not None
                elif k == 7:
                    outs_in = any(arr is not None and arr_patch(arr) is not None for _, arr, _t in o[3])
                if outs_in or any(w is False for _, w in found):
                    ok = False
                    break
                for p, w in found:
                    if w is not None:
                        a = specs[p]
                        patches.append((specs, p, w[0], w[1], a.shape, a.strides, a.dtype))
            elif k == 3:
                if arr_patch(o[4]) is not None or (o[2] is not None and arr_patch(o[2][1]) is not None):
                    ok = False
                    break
            elif k == 4:
                if (o[4] is not None and arr_patch(o[4]) is not None) or (o[7] is not None and arr_patch(o[7]) is not None):
                    ok = False
                    break
            elif k == 6:
                if arr_patch(o[3]) is not None or arr_patch(o[4]) is not None:
                    ok = False
                    break
            elif k == 11:
                if any(arr_patch(x) is not None for x in o[2]) or (o[6] is not None and arr_patch(o[6][0]) is not None):
                    ok = False
                    break
            elif k == 2:
                if tensor_in(o[2]) is not None:
                    ok = False
                    break
            elif k in (12, 13):
                pass                # a stack merged before: its own segments
            elif k == 0:
                # a plain step may write a tensor in place: after the cat that write would now
                # reach the output, so none may follow it
                if seq is lean and i > ci:
                    ok = False
                    break
            else:
                ok = False
                break
        views = []
        if ok:
            for s, v in tape.preset:
                w = tensor_in(v)
                if w is False:
                    ok = False
                    break
                if w is not None:
                    if v.dtype != lean[group[0]][3].dtype:
                        ok = False
                        break
                    base = lean[group[w[0]]][3]
                    eo = (v.data_ptr() - base.data_ptr()) // v.element_size() + offs[w[0]] // v.element_size()
                    views.append((s, tuple(v.shape), v.stride(), eo))
        if not ok:
            # (the argument lists made above hold the same arrays: the ops run as built)
            continue
        h = _Merged(shape, dt, axes, xs)
        flat = h.arr.reshape(-1)
        for n, j in enumerate(group):
            o3 = list(lean[j])
            lean[j] = o3
            e0 = offs[n] // xs[n].itemsize
            seg = flat[e0:e0 + xs[n].size]
            h.segs.append((o3, o3[3], o3[4], torch.from_numpy(seg.reshape(tuple(o3[3].shape))), seg))
        for lst, p, _k, off, shp, strides, adt in patches:
            h.patches.append((lst, p, lst[p], np.ndarray(shp, adt, h.arr, off, strides)))
        ft = torch.from_numpy(flat)
        h.views = [(s, ft.as_strided(size, stride, eo)) for s, size, stride, eo in views]
        lean[ci] = (13, oslot, h)
        lean.insert(min(group), (12, h))
        return _merge_cat_copies(tape, plan)     # positions moved: look for the next cat again


class _Merged:
    """A cat merged into its cache copies (:func:`_merge_cat_copies`): one output array of the tape,
    ``arr``, with every segment, argument array and view over it made once. A call uses it (merged
    mode) when nothing outside holds the tensor ``T`` an earlier call returned (its Python reference
    count and its storage's use count are the tape's own): the copies write their segments of it, the
    readers read them, and the call returns ``T`` with no cat. While a caller holds ``T`` (a decode
    loop feeding the stacked caches back), the call runs as recorded (classic mode): the copies into
    the kept buffers, then the cat into a new array, so a returned tensor is never written again.
    Switching modes reassigns the argument lists (no array is made per call)."""

    __slots__ = ("arr", "T", "axes", "shape", "dt", "xs", "segs", "patches", "views", "merged")

    def __init__(self, shape, dt, axes, xs):
        self.arr = np.empty(shape, dtype=dt)
        self.T = torch.from_numpy(self.arr if axes else self.arr.reshape(()))
        self.shape, self.dt, self.axes, self.xs = shape, dt, axes, xs
        self.segs: List[tuple] = []       # (copy op, kept buffer tensor, its flat array, segment tensor, segment array)
        self.patches: List[tuple] = []    # (argument list, position, array over the kept buffer, array over arr)
        self.views: List[tuple] = []      # (slot, view tensor over arr) of the preset views of the buffers
        self.merged = False

    def free(self) -> bool:
        """Whether only the tape references ``T`` and its storage."""
        try:
            return sys.getrefcount(self.T) == 2 and _USE_COUNT(self.T.untyped_storage()._cdata) == 2
        except Exception:  # noqa: BLE001 (no use count: classic mode)
            return False

    def use(self, merged: bool) -> None:
        if merged == self.merged:
            return
        for o3, bt, bf, st, sf in self.segs:
            o3[3], o3[4] = (st, sf) if merged else (bt, bf)
        for lst, p, orig, new in self.patches:
            lst[p] = new if merged else orig
        self.merged = merged


_USE_COUNT = getattr(torch._C, "_storage_Use_Count", None)


def _merged_out(op, env) -> None:
    """Op 12 (:func:`_merge_cat_copies`): the mode of this call; in merged mode the preset views of
    the buffers are their views over the output array."""
    h = op[1]
    m = h.free()
    h.use(m)
    if m:
        for s, v in h.views:
            env[s] = v


def _merged_cat(op, env) -> None:
    """Op 13: the merged output (merged mode), or the recorded cat into a new array (classic)."""
    h = op[2]
    if h.merged:
        env[op[1]] = h.T
        return
    arr = np.empty(h.shape, dtype=h.dt)
    np.concatenate(h.xs, out=arr.reshape(-1))
    env[op[1]] = torch.from_numpy(arr if h.axes else arr.reshape(()))


def _written(plan) -> frozenset:
    """Every slot a step of the plan writes: never read as a constant's view found once."""
    got = set()
    for st in plan.steps:
        for name in ("out", "dst", "true_slot", "lse_slot"):
            s = getattr(st, name, None)
            if s.__class__ is int:
                got.add(s)
        for s in getattr(st, "outs", None) or ():
            if s.__class__ is int:
                got.add(s)
            elif s.__class__ is tuple:
                got.update(x for x in s if x.__class__ is int)
    return frozenset(got)


def consts_hold(tape: Tape, env: List[Any]) -> bool:
    """Whether every constant the lean ops read as a numpy view found once is still that tensor with
    the same storage address, shape, strides and dtype (so its view is what ``Tensor.numpy()``
    gives on this call).

    Each tensor is first tested by its version counter and address: every in place op that can
    change a tensor's shape, strides or storage (set_, resize_, as_strided_, t_, transpose_,
    squeeze_, unsqueeze_, ...) bumps ``_version``, and an assignment to ``.data`` (which does not) with
    other storage changes the address. Only when the version moved (an in place write of the values,
    a training step's update) or cannot be read (an inference tensor) does the full test run; it then
    records the new version. The full test of 39 weights cost 18 to 24 us of the S7 decode step on its
    host, the fast one about a third (2026-12-16). The constants are the plan's own tensors made at
    compile time (plan.template): a ``.data`` assignment of a same address view to one of them is the
    one change only the full test would see."""
    for c in tape.cfast:
        v = env[c[0]]
        if v is c[1] and c[3] is not None and v._version == c[3] and v.data_ptr() == c[2]:
            continue
        s, t, p, shape, stride, dt = c[4]
        if v is not t or v.data_ptr() != p or v.dtype is not dt or v.stride() != stride or v.shape != shape:
            return False
        c[3] = _version(v)
    return True


def _version(t):
    """``t._version``, or None for a tensor without a version counter (an inference tensor)."""
    try:
        return t._version
    except RuntimeError:
        return None


SERIAL_MAX = 1 << 15          # output elements of a kernel a tape may launch serial at most
SERIAL_TRIES = 5


def _serial_if_faster(ck, kern, arrays, outs, syms):
    """The kernel a tape launches: the serial form of a small parallel numba kernel
    (CompiledKernel.serial_kern) when it is bitwise the parallel one on this call's operands and
    measures faster (a parallel launch costs microseconds of thread wake up, more than a tiny
    body), else ``kern``. ``outs`` (the kernel's output arrays, in its argument order) hold the
    parallel kernel's results of this call."""
    import time
    if max(a.size for a in outs) > SERIAL_MAX or not callable(getattr(ck, "serial_kern", None)):
        return kern
    try:
        ser = ck.serial_kern()
    except Exception:  # noqa: BLE001 (the parallel kernel stands)
        return kern
    if ser is None:
        return kern
    want = [a.copy() for a in outs]
    probe = [np.empty_like(a) for a in outs]
    try:
        ser(*arrays, *probe, *syms)
    except Exception:  # noqa: BLE001
        return kern
    if any(p.tobytes() != w.tobytes() for p, w in zip(probe, want)):
        return kern
    best = {}
    for name, f, out in (("par", kern, outs), ("ser", ser, probe), ("par", kern, outs), ("ser", ser, probe)):
        for _ in range(SERIAL_TRIES):
            t0 = time.perf_counter()
            f(*arrays, *out, *syms)
            dt = time.perf_counter() - t0
            if dt < best.get(name, 1e9):
                best[name] = dt
    if any(a.tobytes() != w.tobytes() for a, w in zip(outs, want)):
        return kern
    return ser if best["ser"] < best["par"] else kern


def _const_step(st, env, consts, out_slots) -> bool:
    """Whether ``st`` gives the same value on every call of the signature: a CreateStep (arange,
    full: a function of the dims alone) or a layout or cast step whose inputs all are such values,
    and its result is an intermediate."""
    name = type(st).__name__
    if name == "CreateStep":
        return not st.in_slots and st.out not in out_slots
    if name == "ImplStep":
        return bool(st.in_slots) and st.out not in out_slots and all(id(env[s]) in consts for s in st.in_slots)
    if name == "AdapterStep":
        return st.dst not in out_slots and id(env[st.src]) in consts
    return False


def _bool_cast(st, env, stable, spans, out_slots) -> bool:
    """Whether ``st`` is an AdapterStep casting a bool view of a kept buffer to a float dtype (exact:
    0 or 1) on the CPU, its result an intermediate: the tape casts into a kept buffer."""
    if type(st).__name__ != "AdapterStep" or st.dst in out_slots:
        return False
    v = env[st.src]
    if not (isinstance(v, torch.Tensor) and v.dtype == torch.bool and id(v) in stable and v.numel()
            and v.device.type == "cpu" and st.dtype in (torch.float32, torch.float64)
            and str(st.device) == "cpu"):
        return False
    p = v.untyped_storage().data_ptr()
    return any(lo <= p < hi for lo, hi in spans)


def _gather_step(st) -> bool:
    """Whether ``st`` is an ``index`` or ``index_select`` step that Truestar's numba kernel runs."""
    return (type(st).__name__ == "IndexStep" and st.node.op in ("index", "index_select")
            and st.native == "numba" and not st.moe_keep and st.lse_slot is None)


def _gather_op(st, env, rt, out_slots, stable) -> Optional[tuple]:
    """The tape op of a gather step the ordinary run just ran (its result in ``env[st.out]``):
    (4, step, plan, kernel entry, input array or None, launch parameters, kept result tensor or None,
    its bits as a flat numpy array or None, the index dim size), or None when this call is not one
    the kernel took or the op's launch is not bitwise the step's result."""
    from . import gather_native as GN
    from .runtime import _index_size
    args = [None if s is None else env[s] for s in st.in_slots]
    x, idx = args[0], args[1:]
    got = env[st.out]
    if not isinstance(x, torch.Tensor) or not isinstance(got, torch.Tensor) or x.device.type != "cpu" \
            or any(t is not None and not isinstance(t, torch.Tensor) for t in idx):
        return None
    key = (st.node.op, st.attrs.get("dim"), "numba", x.dtype, x.device, tuple(x.shape), x.stride(),
           tuple(None if t is None else (t.dtype, t.device, tuple(t.shape), t.stride()) for t in idx))
    p = GN._PLANS.get(key)
    if not p or p.launch is None or got.shape != p.out_shape or got.dtype != x.dtype or not got.is_contiguous():
        return None
    xa = GN._flat(GN._bits(x)) if id(x) in stable else None
    keep = st.out not in out_slots
    out = torch.empty(p.out_shape, dtype=x.dtype) if keep else None
    oarr = GN._bits(out).reshape(-1).numpy() if keep else None
    kern = GN._numba_kernels()[0]
    if p.launch[0] * p.launch[1] <= GN.GATHER_SERIAL_MAX:
        # a small gather (rows by row length): the serial twin, no parallel launch (the result is
        # still compared with the step's below)
        try:
            kern = GN._numba_gather_serial()
        except Exception:  # noqa: BLE001 (the parallel kernel stands)
            pass
    ts = p.index_tensors(idx)
    K = p.launch[9]
    ix = [GN._flat(ts[k]) if k < K else _DUMMY for k in range(GN.K_MAX)]
    flag = np.zeros(1, np.int8)
    o = oarr if keep else GN._bits(torch.empty(p.out_shape, dtype=x.dtype)).reshape(-1).numpy()
    try:
        entry = _entry(kern, [xa if xa is not None else GN._flat(GN._bits(x)), o, flag, *ix[:3], *p.launch])
    except Exception:  # noqa: BLE001
        return None
    op = (4, st, p, entry, xa, p.launch, out, oarr, _index_size(st.node.op, st.attrs, args))
    pend = len(rt.pending)
    res = _gather_run(op, env, rt)
    del rt.pending[pend:]            # the ordinary run's flag stands for this call
    if not same_bits([got], [res]):
        return None
    return op


def _gather_run(op, env, rt) -> torch.Tensor:
    """Launch the gather of a tape op (4, ...) on this call's index tensors; its result."""
    GN = _GN[0]
    if GN is None:
        from . import gather_native as GN
        _GN[0] = GN
    _, st, p, kern, xa, launch, out, oarr, size = op
    rt.node = st.node
    ins = st.in_slots
    x = env[ins[0]]
    ts = p.index_tensors([None if s is None else env[s] for s in ins[1:]])
    if xa is None:
        xa = GN._flat(GN._bits(x))
    if out is None:
        out = torch.empty(p.out_shape, dtype=x.dtype)
        oarr = GN._bits(out).reshape(-1).numpy()
    flag = torch.zeros(1, dtype=torch.int8)
    K = launch[9]
    i0 = GN._flat(ts[0]) if K > 0 else _DUMMY
    i1 = GN._flat(ts[1]) if K > 1 else _DUMMY
    i2 = GN._flat(ts[2]) if K > 2 else _DUMMY
    kern(xa, oarr, flag.numpy(), i0, i1, i2, *launch)
    rt.pending.append((flag, f"{st.node.op}: an index is out of range", st.node.op, st.node, ts[0], size, False))
    env[st.out] = out
    return out


_DUMMY = np.zeros(1, np.int64)
_GN = [None]


def _copy_step(st, out_slots) -> bool:
    """Whether ``st`` is a plain torch ``index_copy`` whose result is an intermediate."""
    return (type(st).__name__ == "IndexStep" and st.node.op == "index_copy" and not st.native
            and not st.moe_keep and st.lse_slot is None and st.out not in out_slots)


def _copy_buffer(st, env, rt) -> Optional[torch.Tensor]:
    """A buffer holding what the ordinary step just wrote to ``env[st.out]``, written by
    :func:`_index_copy_into`, or None when this call's tensors are not ones it takes (a strided or
    differently typed input, or a result that differs in any bit)."""
    x = env[st.in_slots[0]]
    got = env[st.out]
    src = env[st.in_slots[2]]
    if not (isinstance(x, torch.Tensor) and isinstance(got, torch.Tensor) and isinstance(src, torch.Tensor)) \
            or x.device.type != "cpu" or src.dtype != x.dtype or src.device != x.device \
            or got.device.type != "cpu" or x.requires_grad or got.requires_grad or x.numel() == 0 \
            or not x.is_contiguous() or not got.is_contiguous() or x.shape != got.shape \
            or x.dtype != got.dtype:
        return None
    buf = torch.empty(got.shape, dtype=got.dtype)
    try:
        _index_copy_into(st, st.attrs["dim"] % buf.dim(), buf, env, rt)
    except Exception:  # noqa: BLE001 (a dtype numpy or numba has no form of: the torch step stands)
        return None
    if not same_bits([got], [buf]):
        return None
    return buf


def _index_copy_into(st, d: int, buf: torch.Tensor, env, rt) -> None:
    """``index_copy`` of the step's operands written into ``buf`` (contiguous), by the kernel of
    :func:`_copy_kernel` (see :func:`_copy_op`)."""
    _copy_run(_copy_op(st, d, buf, env, rt, set()), env, rt)


def _copy_op(st, d: int, buf: torch.Tensor, env, rt, stable) -> tuple:
    """The tape op (3, step, (source, its array) or None, buffer, its flat array, outer, n, inner,
    kernel) of a kept ``index_copy`` along dim ``d``; the source array is found once when the
    source is a stable value (a kept buffer)."""
    xs = tuple(buf.shape)
    inner = 1
    for n in xs[d + 1:]:
        inner *= n
    src = env[st.in_slots[2]]
    sa = None
    if id(src) in stable:
        try:
            sa = (src, _np(src))
        except (RuntimeError, TypeError):
            sa = None
    bflat = buf.numpy().reshape(-1)
    outer = buf.numel() // (xs[d] * inner) if buf.numel() else 0
    kern = _copy_kernel()
    try:     # the compiled entry for this call's argument types (the same on every replay)
        i = _checked(rt, "index_copy", env[st.in_slots[1]], xs[d], unique=True)
        kern = _entry(kern, [_np(env[st.in_slots[0]]), sa[1] if sa else _np(src), _np(i), bflat, outer, xs[d], inner])
    except Exception:  # noqa: BLE001 (the dispatcher then types every launch)
        pass
    return (3, st, sa, buf, bflat, outer, xs[d], inner, kern, None)


def _checked(rt, op, index, size, unique=False):
    """runtime._checked (bound on first use: this module is imported by runtime)."""
    from .runtime import _checked as f
    globals()["_checked"] = f
    return f(rt, op, index, size, unique)


def _np_once(rt, t):
    """``t``'s numpy view, made once per program call: the S7 decode step's eight index_copy ops read
    the same two cache inputs and the same position index, about 1 us per Tensor.numpy (2026-12-16).
    Kept in ``rt.checked`` (emptied at the start and the end of every call) with the tensor itself, so
    the id cannot be another tensor's; the tape's steps never resize a tensor during a call."""
    key = ("np", id(t))
    hit = rt.checked.get(key)
    if hit is not None and hit[0] is t:
        return hit[1]
    a = _np(t)
    rt.checked[key] = (t, a)
    return a


def _copy_run(op, env, rt) -> None:
    """Replay a kept ``index_copy``: the indices through runtime._index_copy's check (a bad index is
    reported after the call as on the ordinary loop, and the rows written are the clamped ones),
    then one serial numba kernel copies the input whole and writes the source's rows over it: the
    same bytes as torch's out of place copy. With ``sel`` (a select folded in, :func:`_fold_select`)
    the input is that select of ``env[sel[0]]``, taken as a numpy view."""
    _, st, sa, buf, bflat, outer, n, inner, kern, sel = op
    rt.node = st.node
    ins = st.in_slots
    xn = _np_once(rt, env[ins[0]]) if sel is None else _np_once(rt, env[sel[0]])[sel[1]]
    i = _checked(rt, "index_copy", env[ins[1]], n, unique=True)
    sn = sa[1] if sa is not None else _np(env[ins[2]])
    if xn.dtype != bflat.dtype or sn.dtype != bflat.dtype or i.dtype != torch.int64:
        raise RuntimeError(f"[TS1829] index_copy of the tape got an input {xn.dtype} and a source {sn.dtype}, "
                           f"its buffer is {tuple(buf.shape)} {buf.dtype}")
    if not kern(xn, sn, _np_once(rt, i), bflat, outer, n, inner):
        raise RuntimeError(f"[TS1829] index_copy of the tape got a source of {sn.size} entries or an "
                           f"input that is not contiguous, for a buffer {tuple(buf.shape)}")
    env[st.out] = buf


def _reads(plan) -> Optional[Dict[int, int]]:
    """How many times each slot is read by the plan's steps and outputs, or None when a step reads
    slots this does not know of."""
    n: Dict[int, int] = {}
    for st in plan.steps:
        name = type(st).__name__
        if name == "AdapterStep":
            got = [st.src]
        elif name == "DimScalarStep":
            got = []
        elif name in ("KernelStep", "MultiKernelStep", "ImplStep", "IndexStep", "CreateStep", "IntStep"):
            got = list(st.in_slots)
            if name == "IndexStep" and st.lse_slot is not None:
                got.append(st.lse_slot)
        else:
            return None
        for s in got:
            if s is not None:
                n[s] = n.get(s, 0) + 1
    for s in plan.out_slots:
        n[s] = n.get(s, 0) + 1
    return n


def _fold_select(tape, st, env, reads) -> Optional[tuple]:
    """(input slot, numpy index) when the op recorded last is a select whose result only the
    ``index_copy`` step ``st`` reads (as its input): the copy then takes that select as a numpy
    view and the select step is dropped from the tape. None otherwise."""
    if reads is None or not tape.ops or tape.ops[-1][0] != 0:
        return None
    sel = tape.ops[-1][1]
    if type(sel).__name__ != "ImplStep" or sel.nodes[0].op != "select" or len(sel.in_slots) != 1 \
            or sel.out != st.in_slots[0] or reads.get(sel.out) != 1:
        return None
    b = env[sel.in_slots[0]]
    x = env[sel.out]
    if not isinstance(b, torch.Tensor) or not isinstance(x, torch.Tensor):
        return None
    d = sel.attrs["dim"] % b.dim()
    ix = (slice(None),) * d + (int(sel.attrs["index"]),)
    try:
        v = _np(b)[ix]
    except Exception:  # noqa: BLE001
        return None
    xn = _np(x)
    if v.shape != xn.shape or v.strides != xn.strides or v.ctypes.data != xn.ctypes.data:
        return None
    tape.ops.pop()
    return sel.in_slots[0], ix


_COPY = [None]


def _copy_kernel():
    """The serial numba kernel of a kept ``index_copy``: ``o`` = ``x``, then row ``i[j]`` of the
    middle dim (of size ``n``, between ``outer`` and ``inner`` elements) = row ``j`` of ``s``.
    False (nothing written) when the sizes do not fit or ``x`` or ``s`` is not contiguous."""
    k = _COPY[0]
    if k is None:
        import numba

        @numba.njit(cache=True, nogil=True)
        def ts_tape_index_copy(x, s, i, o, outer, n, inner):
            m = i.size
            if x.size != o.size or o.size != outer * n * inner or s.size != outer * m * inner \
                    or not x.flags.c_contiguous or not s.flags.c_contiguous:
                return False
            xf = x.reshape(x.size)
            sf = s.reshape(s.size)
            fi = i.ravel()
            # an element loop, not o[:] = xf: numba's slice assignment checks for overlap and
            # copies through a temporary (5.1 us for 64 KiB on the S7 host against 1.7 us here)
            for t in range(o.size):
                o[t] = xf[t]
            for a in range(outer):
                for j in range(m):
                    ob = (a * n + fi[j]) * inner
                    sb = (a * m + j) * inner
                    for c in range(inner):
                        o[ob + c] = sf[sb + c]
            return True

        k = _COPY[0] = ts_tape_index_copy
    return k


def _flat_cat_op(st, specs, arrays, arr, ospec) -> Optional[tuple]:
    """The tape op (11, None, flat input arrays, shape, dtype, has axes, (flat kept array, its
    tensor) or None, out slot) of a kernel step that is one ``cat`` whose result is its inputs end
    to end (every dim before the cat dim has size 1, every input a C contiguous kept buffer found
    once), or None. The op copies the inputs in order (numpy.concatenate into the flat result): the
    generated kernel indexes every element (14 us for the 4 x 64 KiB KV cache stack of the S7 decode
    step on its host). The order of the kernel's arguments is the order of the result: checked on the bits the
    kernel just wrote (``arr``), with inputs that differ from each other, else no op."""
    nodes = st.nodes
    if len(nodes) != 1 or nodes[0].op != "cat" or st.true_slot is not None or len(arrays) < 2 \
            or len(arrays) != len(nodes[0].inputs) or len(specs) != len(arrays):
        return None
    if any(sp.__class__ is not np.ndarray for sp in specs) or arr.ndim == 0 or not arr.flags.c_contiguous:
        return None
    d = nodes[0].attrs.get("dim", 0)
    if d.__class__ is not int:
        return None
    d = d + arr.ndim if d < 0 else d
    if not 0 <= d < arr.ndim or math.prod(arr.shape[:d]) != 1:
        return None
    if any(a.dtype != arr.dtype or not a.flags.c_contiguous or a.size == 0 for a in arrays) \
            or sum(a.size for a in arrays) != arr.size:
        return None
    flat = tuple(a.reshape(-1) for a in arrays)
    raw = [f.view(np.uint8) for f in flat]
    for i in range(len(raw)):
        for j in range(i):
            if np.array_equal(raw[i], raw[j]):
                return None
    if not np.array_equal(np.concatenate(raw), arr.reshape(-1).view(np.uint8)):
        return None
    if ospec[0] is None:
        _, shape, dt, axes = ospec
        return (11, None, flat, shape, dt, axes, None, st.out)
    return (11, None, flat, None, None, None, (ospec[0].reshape(-1), ospec[1]), st.out)


def _stable_view(st, env, out_slots, stable, spans):
    """The output of a layout step whose inputs are all stable values and whose result is a view
    into a kept buffer (so it has the same storage, offset, shape and strides on every replay and
    always shows that buffer's current contents), or None."""
    if type(st).__name__ != "ImplStep" or st.out in out_slots or not spans:
        return None
    for s in st.in_slots:
        v = env[s]
        if not (isinstance(v, torch.Tensor) and id(v) in stable):
            return None
    o = env[st.out]
    if not isinstance(o, torch.Tensor) or o.numel() == 0:
        return None
    p = o.untyped_storage().data_ptr()
    return o if any(lo <= p < hi for lo, hi in spans) else None


def _entry(kern, args):
    """The compiled entry of the numba kernel for these argument types (the dispatcher's own
    type lookup skipped on every replay), or the dispatcher itself. A kernel wrapped by
    kernel/cpu_threads.locked is unwrapped: run() then holds the launch lock for the whole replay."""
    kern = getattr(kern, "ts_unlocked", kern)
    try:
        sig = tuple(kern.typeof_pyval(a) for a in args)
        f = kern.overloads[sig].entry_point
        return f if callable(f) else kern
    except Exception:  # noqa: BLE001
        return kern


class _TooBig(Exception):
    pass


def _np(v):
    try:
        return v.numpy()
    except RuntimeError:      # a tensor that requires grad
        return v.detach().numpy()


def run(tape: Tape, plan, env: List[Any], rt) -> List[torch.Tensor]:
    """Replay ``tape`` on ``env`` (the plan's constants and this call's inputs); the outputs.
    On numba's workqueue threading layer the whole replay holds the process wide launch lock
    (kernel/cpu_threads.py, TS1835): two threads never launch parallel kernels at once."""
    from ..kernel import cpu_threads as CT
    s = CT.SERIAL[0]
    if s is None:
        s = CT.ensure()
    if s:
        with CT.LOCK:
            return _replay(tape, plan, env, rt)
    return _replay(tape, plan, env, rt)


def _replay(tape: Tape, plan, env: List[Any], rt) -> List[torch.Tensor]:
    ops = tape.lean
    cone = None
    if ops is not None and consts_hold(tape, env):
        for s, v in tape.preset:
            env[s] = v
        cone = tape.cone
    else:
        ops = tape.ops
    _run_ops(ops, env, rt)
    if cone is not None:
        deferred, fins, out, ts, dt = cone
        if all(math.isfinite(env[s].item()) for s in fins):
            # the flag kernel's result for False (_flag_cone): 0.0, and its bool (as ``t != 0``
            # gives it: shape (), bool), each new on every call as the kernel's
            env[out] = torch.from_numpy(np.zeros((1,), dtype=dt).reshape(()))
            env[ts] = torch.from_numpy(np.zeros((1,), dtype=np.bool_).reshape(()))
        else:
            _run_ops(deferred, env, rt)
    return own_outputs(tape, [env[s] for s in plan.out_slots])


def _run_ops(ops, env: List[Any], rt) -> None:
    from_numpy = torch.from_numpy
    for op in ops:
        k = op[0]
        if k == 8:
            op[1](*op[2])
            env[op[3]] = op[4]
            continue
        if k == 9:
            _, kern, arrays, shape, dt, axes, syms, out = op
            arr = np.empty(shape, dtype=dt)
            kern(*arrays, arr, *syms)
            env[out] = from_numpy(arr if axes else arr.reshape(()))
            continue
        if k == 0:
            op[1].run(env, rt)
            continue
        if k == 2:
            env[op[1]] = op[2]
            continue
        if k == 3:
            _copy_run(op, env, rt)
            continue
        if k == 4:
            _gather_run(op, env, rt)
            continue
        if k == 5:
            _, kern, specs, ospec, syms, out, ts, arr, tb, tt = op
            kern(*_arrays(specs, env), arr, *syms)
            np.not_equal(arr, 0, out=tb)
            env[out] = ospec[1]
            env[ts] = tt
            continue
        if k == 10:
            _, kern, specs, dt, syms, out, ts = op
            arr = np.empty((1,), dtype=dt)
            kern(*_arrays(specs, env), arr, *syms)
            env[out] = t = from_numpy(arr.reshape(()))
            env[ts] = t != 0
            continue
        if k == 6:
            np.copyto(op[4], op[3], casting="unsafe")
            env[op[2]] = op[5]
            continue
        if k == 11:
            _, kern, xs, shape, dt, axes, kept, out = op
            if kept is None:
                arr = np.empty(shape, dtype=dt)
                np.concatenate(xs, out=arr.reshape(-1))
                env[out] = from_numpy(arr if axes else arr.reshape(()))
            else:
                np.concatenate(xs, out=kept[0])
                env[out] = kept[1]
            continue
        if k == 12:
            _merged_out(op, env)
            continue
        if k == 13:
            _merged_cat(op, env)
            continue
        if k == 7:
            _, kern, specs, ospecs, syms = op
            res = []
            for slot, arr, t in ospecs:
                if arr is None:
                    shape, dt, axes = t
                    arr = np.empty(shape, dtype=dt)
                    env[slot] = from_numpy(arr if axes else arr.reshape(()))
                else:
                    env[slot] = t
                res.append(arr)
            kern(*_arrays(specs, env), *res, *syms)
            continue
        _, kern, specs, ospec, syms, out = op
        arrays = _arrays(specs, env)
        arr = ospec[0]
        if arr is None:
            _, shape, dt, axes = ospec
            arr = np.empty(shape, dtype=dt)
            kern(*arrays, arr, *syms)
            env[out] = from_numpy(arr if axes else arr.reshape(()))
        else:
            kern(*arrays, arr, *syms)
            env[out] = ospec[1]


def own_outputs(tape: Tape, outs: List[torch.Tensor]) -> List[torch.Tensor]:
    """Outputs that share memory with a kept buffer (a view of an intermediate) are copied: the
    next call writes that buffer again."""
    if not tape.kept:
        return outs
    spans, starts = tape.spans, tape.starts
    res = []
    for o in outs:
        if isinstance(o, torch.Tensor) and o.numel():
            p = o.untyped_storage().data_ptr()
            j = bisect_right(starts, p) - 1
            if j >= 0 and p < spans[j][1]:
                o = o.clone()
        res.append(o)
    return res


def same_bits(a: List[Any], b: List[Any]) -> bool:
    """Whether two output lists are equal bit for bit (floats compared as bytes, NaN payloads too)."""
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if not isinstance(x, torch.Tensor):
            if x != y:
                return False
            continue
        if x.shape != y.shape or x.dtype != y.dtype:
            return False
        if x.is_floating_point() or x.is_complex():
            xb = x.detach().contiguous().reshape(-1).view(torch.uint8)
            yb = y.detach().contiguous().reshape(-1).view(torch.uint8)
            if not torch.equal(xb, yb):
                return False
        elif not torch.equal(x, y):
            return False
    return True
