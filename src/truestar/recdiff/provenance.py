"""NaN and Inf provenance: the op that produced a non finite value from finite inputs.

One bit per ATen op: set when the op's floating output holds a NaN or an Inf while every floating
input it read was finite. The bit is stored sparsely (the ops whose bit is set) in the recording
header, next to the module call they ran under, so `truestar diff` and `truestar splice` can name
the op where non finite values begin instead of the module where someone first noticed them.

Non finite values are followed forward: every non finite tensor carries the set of origin ops it
descends from (a NaN that flows through ten later ops still names the one op that made it). So
the report says which origins reach the model output. An origin that a later `where` masks away
(the textbook `where(x > 0, sqrt(x), 0)`) is listed but never blamed for a non finite output.

An op whose non finite output comes from a non finite constant argument (`masked_fill(mask,
-inf)` in attention, `full(-inf)`) is marked `constant`: the value is written on purpose, so
it is named only when nothing else explains a non finite output.

    with NonfiniteWatch(model) as w:
        out = model(x)
    print(w.summary())

A backward pass run inside the watch is followed too. Each ATen op the autograd engine runs
belongs to a backward node, and each node was made by one forward call: the watch notes, while
the forward runs with gradients on, which module and which line of the user's code made each
node. A backward op that writes a NaN or an Inf from finite gradients and saved values is a
backward origin, named with its node (`SqrtBackward0`), the forward op, module and line that
made the node (`summary()["backward"]`).

    with NonfiniteWatch(model, backward=True) as w:
        model(x).sum().backward()
    print(describe_backward(w.summary()))
"""

from __future__ import annotations

import math
import os
import sys
import weakref
from typing import Any, Callable, Dict, List, Optional, Set

import torch
from torch import nn

ORIGIN_CAP = 32  # origins described in full; the count of the rest is kept
EXTERNAL = -1  # a non finite value the run did not make: a model input, a parameter or a buffer
BACKWARD_BASE = 1 << 40  # backward origin ids start here, apart from the forward ones
_TORCH_DIR = os.path.dirname(os.path.abspath(torch.__file__))
_OWN_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _user_line() -> Optional[str]:
    """file:line of the innermost frame outside torch and Truestar (the user's forward code)."""
    f = sys._getframe(2)
    while f is not None:
        path = os.path.abspath(f.f_code.co_filename)
        if not (path.startswith(_TORCH_DIR) or path.startswith(_OWN_DIR)):
            return f"{os.path.basename(path)}:{f.f_lineno}"
        f = f.f_back
    return None


def _float_leaves(obj: Any) -> List[torch.Tensor]:
    from ..capture import flatten_tensors

    return [t for t in flatten_tensors(obj)
            if isinstance(t, torch.Tensor) and (t.is_floating_point() or t.is_complex())]


def _const_nonfinite(obj: Any) -> bool:
    """A non tensor argument that is a NaN or an infinity (a fill value, a scalar operand)."""
    if isinstance(obj, bool):
        return False
    if isinstance(obj, float):
        return not math.isfinite(obj)
    if isinstance(obj, complex):
        return not (math.isfinite(obj.real) and math.isfinite(obj.imag))
    if isinstance(obj, (list, tuple)):
        return any(_const_nonfinite(x) for x in obj)
    if isinstance(obj, dict):
        return any(_const_nonfinite(v) for v in obj.values())
    return False


def _all_finite(t: torch.Tensor) -> bool:
    if t.numel() == 0:
        return True
    return bool(torch.isfinite(t).all())


def nonfinite_kind(t: torch.Tensor) -> Optional[str]:
    """"nan", "inf" or "nan+inf" for a floating tensor holding such values, else None.

    Args:
        t: any tensor; integer and boolean tensors are always None.
    """
    if not (t.is_floating_point() or t.is_complex()) or t.numel() == 0:
        return None
    nan = bool(torch.isnan(t).any())
    inf = bool(torch.isinf(t).any())
    if nan and inf:
        return "nan+inf"
    return "nan" if nan else ("inf" if inf else None)


def origin_kind(args: Any, kwargs: Any, outputs: List[torch.Tensor]) -> Optional[str]:
    """The provenance bit of one op from copies of its inputs (taken before it ran) and outputs.

    Returns "nan", "inf" or "nan+inf" when an output holds such values and every floating input
    was finite, "constant:<kind>" when the only non finite input is a constant argument, and None
    otherwise.

    Args:
        args: the op's positional arguments, copied before the op ran (in place ops change them).
        kwargs: the op's keyword arguments, copied the same way.
        outputs: the op's output tensors.
    Example:
        import torch
        from truestar import recdiff

        nan = torch.tensor([float("nan")])
        assert recdiff.origin_kind((torch.zeros(1),), {}, [nan]) == "nan"      # a finite input made a NaN
        assert recdiff.origin_kind((nan,), {}, [nan]) is None                  # the NaN came in
        assert recdiff.origin_kind((torch.ones(1),), {}, [torch.ones(1)]) is None
        print("ok")
    """
    kinds = [k for k in (nonfinite_kind(t) for t in outputs) if k]
    if not kinds:
        return None
    if not all(_all_finite(t) for t in _float_leaves((args, kwargs))):
        return None
    kind = _merge(kinds)
    return f"constant:{kind}" if _const_nonfinite((args, kwargs)) else kind


def _merge(kinds: List[str]) -> str:
    nan = any("nan" in k for k in kinds)
    inf = any("inf" in k for k in kinds)
    return "nan+inf" if nan and inf else ("nan" if nan else "inf")


def _first_index(t: torch.Tensor) -> List[int]:
    bad = (~torch.isfinite(t)).reshape(-1).nonzero()
    if bad.numel() == 0:
        return []
    flat = int(bad[0, 0])
    out: List[int] = []
    for size in reversed(list(t.shape)):
        out.append(flat % size)
        flat //= size
    return list(reversed(out))


class NonfiniteWatch:
    """Context manager: set the provenance bit of every ATen op `model` runs, and follow non
    finite values forward to the model output.

    Args:
        model: the module to watch; its module calls name where each op ran (keys like
            `layers.13#0`, the keys `truestar record` uses). None watches ops only.
        skip: a function returning True while ops must be ignored (the recorder's own copies).
        cap: origins described in full.
        backward: also note, while the forward runs, which module, forward op and line made each
            backward node, so a backward origin is named with them. Without it a backward origin
            is named by its node and ATen op only.
    """

    def __init__(self, model: Optional[nn.Module] = None,
                 skip: Optional[Callable[[], bool]] = None, cap: int = ORIGIN_CAP,
                 backward: bool = False):
        self.model = model
        self.backward = backward
        self.skip = skip
        self.cap = cap
        self.ops_checked = 0
        self.origins: List[Dict[str, Any]] = []
        self.origins_total = 0
        self.output_nonfinite: Optional[bool] = None
        self.output_origins: Set[int] = set()
        self._taint: Dict[int, Any] = {}  # id(tensor) -> (weakref, frozenset of origin ids)
        self._stack: List[str] = []
        self._counts: Dict[str, int] = {}
        self._handles: List[Any] = []
        self._mode = None
        self._fn_mode = None
        self._root = model
        # backward: forward node sequence number -> (module, forward op, user line)
        self._made: Dict[int, Dict[str, Any]] = {}
        self.bw_ops_checked = 0
        self.bw_origins: List[Dict[str, Any]] = []
        self.bw_origins_total = 0

    # -- taint bookkeeping
    def _origins_of(self, t: torch.Tensor) -> Optional[frozenset]:
        got = self._taint.get(id(t))
        if got is not None and got[0]() is t:
            return got[1]
        return None

    def _mark(self, t: torch.Tensor, origins: frozenset) -> None:
        key = id(t)
        try:
            ref = weakref.ref(t, lambda _r, k=key, s=self._taint: s.pop(k, None))
        except TypeError:
            return
        self._taint[key] = (ref, origins)

    def _input_origins(self, t: torch.Tensor, finite: Optional[bool]) -> frozenset:
        known = self._origins_of(t)
        if known is not None:
            return known
        if finite is None:
            finite = _all_finite(t)
        return frozenset() if finite else frozenset([EXTERNAL])

    def _on_op(self, func, args, kwargs):
        if self.skip is not None and self.skip():
            return func(*args, **kwargs)
        ins = _float_leaves((args, kwargs))
        before: Optional[List[bool]] = None
        if getattr(func, "_schema", None) is not None and func._schema.is_mutable:
            before = [_all_finite(t) for t in ins]  # an in place op overwrites its inputs
        node = torch._C._current_autograd_node()
        out = func(*args, **kwargs)
        if node is not None:
            return self._on_backward_op(func, args, kwargs, ins, before, out, node)
        self.ops_checked += 1
        index = self.ops_checked
        outs = _float_leaves(out)
        bad = [t for t in outs if not _all_finite(t)]
        if not bad:
            for t in outs:  # an in place op that cleaned a tainted tensor
                if self._origins_of(t) is not None:
                    self._taint.pop(id(t), None)
            return out
        parents: frozenset = frozenset()
        for i, t in enumerate(ins):
            parents = parents | self._input_origins(t, None if before is None else before[i])
        if not parents:
            kind = _merge([nonfinite_kind(t) or "nan" for t in bad])
            constant = _const_nonfinite((args, kwargs))
            oid = self.origins_total
            self.origins_total += 1
            if len(self.origins) < self.cap:
                first = bad[0]
                path = list(self._stack)
                self.origins.append({
                    "id": oid, "op_index": index, "op": str(func),
                    "module": path[-1] if path else None, "path": path,
                    "kind": kind, "constant": constant,
                    "nan": int(sum(int(torch.isnan(t).sum()) for t in bad)),
                    "inf": int(sum(int(torch.isinf(t).sum()) for t in bad)),
                    "numel": int(sum(t.numel() for t in bad)),
                    "shape": list(first.shape), "dtype": str(first.dtype).replace("torch.", ""),
                    "first_index": _first_index(first),
                })
            parents = frozenset([oid])
        for t in bad:
            self._mark(t, parents)
        return out

    def _on_backward_op(self, func, args, kwargs, ins, before, out, node):
        self.bw_ops_checked += 1
        index = self.bw_ops_checked
        bad = [t for t in _float_leaves(out) if not _all_finite(t)]
        if not bad:
            return out
        parents: frozenset = frozenset()
        for i, t in enumerate(ins):
            parents = parents | self._input_origins(t, None if before is None else before[i])
        if not parents:
            oid = BACKWARD_BASE + self.bw_origins_total
            self.bw_origins_total += 1
            if len(self.bw_origins) < self.cap:
                first = bad[0]
                try:
                    made = self._made.get(int(node._sequence_nr()), {})
                except Exception:
                    made = {}
                self.bw_origins.append({
                    "id": oid, "op_index": index, "op": str(func), "node": node.name(),
                    "module": made.get("module"), "forward_op": made.get("op"),
                    "source": made.get("source"),
                    "kind": _merge([nonfinite_kind(t) or "nan" for t in bad]),
                    "constant": _const_nonfinite((args, kwargs)),
                    "nan": int(sum(int(torch.isnan(t).sum()) for t in bad)),
                    "inf": int(sum(int(torch.isinf(t).sum()) for t in bad)),
                    "numel": int(sum(t.numel() for t in bad)),
                    "shape": list(first.shape), "dtype": str(first.dtype).replace("torch.", ""),
                    "first_index": _first_index(first),
                })
            parents = frozenset([oid])
        for t in bad:
            self._mark(t, parents)
        return out

    def _on_function(self, func, args, kwargs):
        """Above autograd: note which module and line made each new backward node."""
        out = func(*args, **kwargs)
        if not torch.is_grad_enabled() or torch._C._current_autograd_node() is not None:
            return out
        if self.skip is not None and self.skip():
            return out
        line = None
        for t in _float_leaves(out):
            fn = t.grad_fn
            if fn is None:
                continue
            try:
                seq = int(fn._sequence_nr())
            except Exception:
                continue
            if seq in self._made:
                continue
            if line is None:
                line = _user_line() or ""
            self._made[seq] = {"module": self._stack[-1] if self._stack else None,
                               "op": getattr(func, "__name__", str(func)), "source": line or None}
        return out

    def grads_nonfinite(self) -> List[str]:
        """Names of the watched model's parameters whose .grad holds a NaN or an Inf."""
        if self.model is None:
            return []
        from torch.utils._python_dispatch import _disable_current_modes

        with _disable_current_modes():
            return [n for n, p in self.model.named_parameters()
                    if p.grad is not None and not _all_finite(p.grad)]

    # -- module names
    def _pre(self, name: str):
        def hook(module, args, kwargs):
            idx = self._counts.get(name, 0)
            self._counts[name] = idx + 1
            self._stack.append(f"{name}#{idx}")

        return hook

    def _post(self, name: str):
        def hook(module, args, kwargs, output):
            if self._stack:
                self._stack.pop()
            if module is self._root and not self._stack:
                self.observe_output(output)

        return hook

    def observe_output(self, output: Any) -> None:
        """Note which origins reach `output` (called for the root module's output).

        Args:
            output: the model output (a tensor or nested containers of tensors).
        """
        from torch.utils._python_dispatch import _disable_current_modes

        reach: Set[int] = set()
        nonfinite = False
        # Every dispatch mode is off for these checks, so an op counter running inside this
        # watch (the recorder's) never counts them as the model's own ops.
        with _disable_current_modes():
            for t in _float_leaves(output):
                if _all_finite(t):
                    continue
                nonfinite = True
                reach |= set(self._input_origins(t, False))
        self.output_nonfinite = nonfinite
        self.output_origins = reach

    def __enter__(self) -> "NonfiniteWatch":
        from torch.utils._python_dispatch import TorchDispatchMode

        from ..capture import ROOT

        watch = self

        class _Mode(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                return watch._on_op(func, args, kwargs or {})

        if self.model is not None:
            for name, mod in self.model.named_modules():
                label = name or ROOT
                self._handles.append(mod.register_forward_pre_hook(self._pre(label),
                                                                   with_kwargs=True))
                self._handles.append(mod.register_forward_hook(self._post(label),
                                                               with_kwargs=True))
        class _Fn(torch.overrides.TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                return watch._on_function(func, args, kwargs or {})

        if self.backward:  # off by default: a function mode changes which ATen ops some calls take
            self._fn_mode = _Fn()
            self._fn_mode.__enter__()
        self._mode = _Mode()
        self._mode.__enter__()
        return self

    def __exit__(self, *exc) -> None:
        if self._mode is not None:
            self._mode.__exit__(*exc)
            self._mode = None
        if self._fn_mode is not None:
            self._fn_mode.__exit__(*exc)
            self._fn_mode = None
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def summary(self) -> Dict[str, Any]:
        """The provenance record: plain JSON values, stored in the recording header. When a
        backward pass ran inside the watch, `backward` holds its record (backward_summary)."""
        rec = summarize(self.ops_checked, self.origins, self.origins_total,
                        self.output_nonfinite, sorted(self.output_origins))
        if self.bw_ops_checked:
            rec["backward"] = backward_summary(self.bw_ops_checked, self.bw_origins,
                                               self.bw_origins_total, self.grads_nonfinite(),
                                               rec)
        return rec


def backward_summary(ops_checked: int, origins: List[Dict[str, Any]], total: int,
                     grads_nonfinite: List[str], forward: Dict[str, Any]) -> Dict[str, Any]:
    """The backward provenance record and the origin to name.

    The named origin is the earliest backward origin that is not a constant (else the earliest):
    the backward runs in reverse order of the forward, and every later non finite gradient
    descends from the earliest one or from the forward. A forward output that already holds a NaN
    or an Inf is named by the forward record instead (`from_forward`).

    Args:
        ops_checked: ATen ops the backward pass ran.
        origins: the described backward origins, in run order.
        total: every backward origin, described or not.
        grads_nonfinite: names of parameters whose gradient holds a NaN or an Inf.
        forward: the forward record (summarize()), to tell a forward NaN apart.
    """
    arithmetic = [o for o in origins if not o["constant"]]
    named = (arithmetic or origins or [None])[0]
    fwd = None
    if named is None and grads_nonfinite:
        # no backward op made them: a value the forward made and saved (masked out of the output
        # by a where, as in where(x > 0, sqrt(x), 0)) entered the backward
        f_all = forward.get("origins") or []
        fwd = ([o for o in f_all if not o["constant"]] or f_all or [None])[0]
    return {
        "ops_checked": ops_checked,
        "origins": origins,
        "origins_total": total,
        "grads_nonfinite": list(grads_nonfinite),
        "from_forward": bool(forward.get("output_nonfinite")),
        "named_origin": named,
        "forward_origin": fwd,
    }


def describe_backward(summary: Optional[Dict[str, Any]]) -> Optional[str]:
    """One line naming where non finite gradients began, or None when the backward pass made
    none.

    Args:
        summary: a provenance record (NonfiniteWatch.summary()) of a run with a backward pass.
    """
    bw = (summary or {}).get("backward")
    if not bw:
        return None
    o = bw.get("named_origin")
    if o is None:
        if bw.get("from_forward"):
            return "the gradients hold NaN or Inf because the forward output does: " + (
                describe(summary) or "see the forward record")
        if bw.get("grads_nonfinite"):
            head = ("the gradients of " + ", ".join(bw["grads_nonfinite"][:4]) + " hold NaN or Inf "
                    "that no backward op made from finite values")
            f = bw.get("forward_origin")
            if f is None:
                return head + " (they came from the model's inputs or parameters)"
            where = f" under {f['module']}" if f.get("module") else ""
            return (head + f": the forward op {f['op']}{where} (op {f['op_index']} of the run) made a "
                    "non finite value that the output does not hold but its backward reads (a "
                    "masked branch such as where(x > 0, sqrt(x), 0) still differentiates sqrt)")
        return None
    what = {"nan": "NaN", "inf": "Inf", "nan+inf": "NaN and Inf"}[o["kind"]]
    made = ""
    if o.get("forward_op"):
        made = f" (the backward of {o['forward_op']}"
        made += f" under {o['module']}" if o.get("module") else ""
        made += f" at {o['source']}" if o.get("source") else ""
        made += ")"
    at = f" at index {tuple(o['first_index'])}" if o.get("first_index") else ""
    return (f"{o['op']} in {o['node']}{made} produced the first {what} of the backward pass from "
            f"finite gradients{at}: {o['nan']} NaN, {o['inf']} Inf of {o['numel']} elements")


def summarize(ops_checked: int, origins: List[Dict[str, Any]], total: int,
              output_nonfinite: Optional[bool], output_origins: List[int]) -> Dict[str, Any]:
    """Build the provenance record and pick the origin to name.

    Args:
        ops_checked: ATen ops whose bit was computed.
        origins: the described origins, in run order.
        total: every origin, described or not.
        output_nonfinite: whether the model output holds a NaN or an Inf (None: not observed).
        output_origins: origin ids (and EXTERNAL) that reach the output.
    """
    reach = set(output_origins)
    named = None
    if output_nonfinite:
        hits = [o for o in origins if o["id"] in reach]
        arithmetic = [o for o in hits if not o["constant"]]
        named = (arithmetic or hits or [None])[0]
    return {
        "ops_checked": ops_checked,
        "origins": origins,
        "origins_total": total,
        "output_nonfinite": output_nonfinite,
        "output_origins": [i for i in sorted(reach) if i != EXTERNAL],
        "output_from_inputs": EXTERNAL in reach,
        "named_origin": named,
    }


def describe(summary: Optional[Dict[str, Any]]) -> Optional[str]:
    """One line naming where a non finite output began, or None when the output is finite.

    Args:
        summary: a provenance record (NonfiniteWatch.summary(), or a recording header's
            `nonfinite`).
    """
    if not summary or not summary.get("output_nonfinite"):
        return None
    o = summary.get("named_origin")
    if o is None:
        if summary.get("output_from_inputs"):
            return ("the output holds NaN or Inf that came from the model's inputs, parameters "
                    "or buffers, not from an op")
        return "the output holds NaN or Inf; no origin op was described (over the cap)"
    where = f" under {o['module']}" if o.get("module") else ""
    what = {"nan": "NaN", "inf": "Inf", "nan+inf": "NaN and Inf"}[o["kind"]]
    how = "from a non finite constant argument" if o["constant"] else "from finite inputs"
    at = f" at index {tuple(o['first_index'])}" if o.get("first_index") else ""
    return (f"{o['op']}{where} (op {o['op_index']} of the run) produced the first {what} "
            f"{how}{at}: {o['nan']} NaN, {o['inf']} Inf of {o['numel']} elements")
