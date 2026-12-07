"""Where ``ops.debug_print`` sends values (docs/FRONTEND.md, "Debug print").

By default each value is printed to stdout as ``[truestar] <label> f32[4, 8]: tensor(...)`` (with
``summary=True`` only shape, min, max, mean and the count of non finite entries). Inside
``with truestar.debug.capture() as got:`` values are recorded instead, as ``(label, tensor)`` pairs
in the order the steps ran, which is what tests and tools read.

A compiled call that runs a float64 verification of its own result (the first call of a checked
executor) runs the program twice; the verification run is muted, so each print appears once per
call with the values the caller gets. A compile cache canary run (made up inputs) never prints, and a
replay that the cache may still refuse holds its prints until it is accepted (dropped if refused).

Args:
    label: what ``ops.debug_print(x, label, summary)`` was given as its name; the first item of each recorded pair.
    summary: whether the print was a shape, min, max, mean and non finite count line instead of the values.
Returns:
    ``capture()`` yields a list that fills with ``(label, tensor)`` pairs in the order the prints ran. The other
    context managers (``muted``, ``silent``, ``held``, ``live``) return nothing and are used by the compiled
    executors and the compile cache.
Example:
    import torch
    import truestar
    from truestar import Tensor, ops


    @truestar.native
    def f(x: Tensor[3, "f64"]) -> Tensor["f64"]:
        h = ops.debug_print(x * 2.0, "doubled")
        return ops.sum(h)


    x = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    with truestar.debug.capture() as got:
        value = f(x)
    assert [label for label, _ in got] == ["doubled"], got
    assert torch.equal(got[0][1], x * 2.0) and float(value) == 12.0
    with truestar.debug.capture() as again:        # a second capture records its own prints only
        f(x)
    assert len(again) == 1 and len(got) == 1
"""

from __future__ import annotations

import contextlib
import threading
from typing import List, Tuple

import torch

_local = threading.local()


def _sinks() -> List[list]:
    s = getattr(_local, "sinks", None)
    if s is None:
        s = _local.sinks = []
    return s


@contextlib.contextmanager
def capture():
    """Record debug prints instead of printing them: yields a list of ``(label, tensor)``."""
    got: List[Tuple[str, torch.Tensor]] = []
    _sinks().append(got)
    try:
        yield got
    finally:
        _sinks().remove(got)


@contextlib.contextmanager
def muted():
    """Drop debug prints (used around verification reruns)."""
    prev = getattr(_local, "muted", 0)
    _local.muted = prev + 1
    try:
        yield
    finally:
        _local.muted = prev


@contextlib.contextmanager
def live():
    """Inside a muted call, the step that really runs the program prints (compiled host steps)."""
    prev = getattr(_local, "live", 0)
    _local.live = prev + 1
    try:
        yield
    finally:
        _local.live = prev


@contextlib.contextmanager
def silent():
    """Drop every debug print, even from a step that prints inside a muted call: a run on made up
    inputs (the compile cache canary) prints nothing the caller computes."""
    prev = getattr(_local, "silent", 0)
    _local.silent = prev + 1
    try:
        yield
    finally:
        _local.silent = prev


@contextlib.contextmanager
def held():
    """Keep the prints of a run that may still be thrown away: yields the held prints, which
    ``release`` delivers once the run is kept. Prints that are not released are dropped."""
    got: List[Tuple[str, torch.Tensor, bool]] = []
    stack = getattr(_local, "held", None)
    if stack is None:
        stack = _local.held = []
    stack.append(got)
    try:
        yield got
    finally:
        stack.remove(got)


def release(got) -> None:
    """Deliver prints kept by ``held``, in the order they were made."""
    for label, x, summary in got:
        _deliver(label, x, summary)


def _type(t: torch.Tensor) -> str:
    names = {torch.float32: "f32", torch.float64: "f64", torch.float16: "f16", torch.bfloat16: "bf16",
             torch.int64: "i64", torch.int32: "i32", torch.bool: "bool"}
    return f"{names.get(t.dtype, str(t.dtype))}{list(t.shape)}"


def emit(label: str, x: torch.Tensor, summary: bool = False) -> None:
    """Print a debug value, or hold it when prints are held; nothing when silenced or muted.

    Args:
        label: the label.
        x: the tensor.
        summary: print a summary instead of the values.
    """
    if getattr(_local, "silent", 0):
        return
    if getattr(_local, "muted", 0) and not getattr(_local, "live", 0):
        return
    stack = getattr(_local, "held", None)
    if stack:
        stack[-1].append((label, x.detach().clone(), summary))
        return
    _deliver(label, x, summary)


def _deliver(label: str, x: torch.Tensor, summary: bool) -> None:
    sinks = _sinks()
    if sinks:
        sinks[-1].append((label, x.detach().clone()))
        return
    head = f"[truestar] {label} {_type(x)}".replace("  ", " ")
    if summary and x.numel() and x.dtype.is_floating_point:
        f = x.detach().double()
        fin = torch.isfinite(f)
        nf = int((~fin).sum())
        v = f[fin] if nf else f
        stats = (f"min {float(v.min()):.6g} max {float(v.max()):.6g} mean {float(v.mean()):.6g}" if v.numel()
                 else "no finite entries")
        print(f"{head}: {stats}, non finite {nf}", flush=True)
    else:
        print(f"{head}: {x.detach()}", flush=True)
