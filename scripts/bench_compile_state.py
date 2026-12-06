"""A clean torch.compile state for every compiled baseline side of a bench script.

dynamo keys its compiled entries on the Python code object it compiled. A module's ``forward``, a
library function such as ``flex_attention`` and a lambda defined inside a case function are the same
code object in every case, so a script that builds a new ``torch.compile`` per case adds entries to
one list: later cases recompile with automatic dynamic shapes (a generic kernel) and, past
``recompile_limit`` (8), run the frame eagerly (FlexAttention then runs its unfused reference). Both
slow the torch.compile baseline Truestar is compared against.

* ``strict_compile(target, mode)``: ``torch.compile`` of a wrapper with a code object of its own (a
  copy made for this side), ``dynamic=False``. Every side starts with no entries and never shares
  them with another side or case, and a side's sibling sides in the same case keep their graphs
  (a ``torch._dynamo.reset()`` between sides would drop them and their CUDA graph trees).
* ``fresh_compile_state()``: ``torch._dynamo.reset()`` at the start of every case, outside every
  timer (frees the earlier cases' graphs and CUDA graph trees).
* ``CompileGuard``: around a row's build and timing. A recompile limit hit raises
  (``fail_on_recompile_limit_hit``) and is recorded, as is FlexAttention's "called without
  torch.compile" warning (re-armed for every row); a row with ``problems`` is a failed row.
"""

from __future__ import annotations

import gc
import logging
import types
import warnings


def fresh_compile_state() -> None:
    """Forget every compiled entry, guard and CUDA graph tree of earlier cases."""
    import torch
    torch._dynamo.reset()
    gc.collect()


def isolated(target):
    """A function that calls ``target`` and whose code object belongs to it alone."""
    def side(*args, **kwargs):
        return target(*args, **kwargs)
    return types.FunctionType(side.__code__.replace(), side.__globals__, "side", None, side.__closure__)


def strict_compile(target, mode=None, **kw):
    """torch.compile of ``target`` (a module or function) on a code object of its own, static shapes."""
    import torch
    fn = isolated(target)
    c = torch.compile(fn, mode=None if mode in (None, "default") else mode, dynamic=False, **kw)
    c.side_code = fn.__code__
    return c


def compiled_entries(fn_or_code) -> int:
    """How many dynamo cache entries hang on a function's (or a module's forward's) code object."""
    import torch
    from torch._dynamo.eval_frame import _debug_get_cache_entry_list
    if isinstance(fn_or_code, torch.nn.Module):
        fn_or_code = type(fn_or_code).forward
    code = getattr(fn_or_code, "side_code", None) or getattr(fn_or_code, "__code__", fn_or_code)
    return len(_debug_get_cache_entry_list(code))


EAGER_FLEX = "flex_attention called without torch.compile"


class _Grab(logging.Handler):
    def __init__(self, sink):
        super().__init__(logging.WARNING)
        self.sink = sink

    def emit(self, rec):
        try:
            msg = rec.getMessage()
        except Exception:  # noqa: BLE001
            return
        if "recompile_limit" in msg or "cache_size_limit" in msg:
            self.sink.append("dynamo recompile limit hit: " + msg.splitlines()[0][:160])


class CompileGuard:
    """Records what would silently degrade a compiled baseline during one row."""

    def __init__(self):
        self.problems = []

    def __enter__(self):
        import torch
        self._cfg = torch._dynamo.config.patch(fail_on_recompile_limit_hit=True)
        self._cfg.__enter__()
        self._h = _Grab(self.problems)
        self._loggers = [logging.getLogger(n) for n in ("torch._dynamo", "torch")]
        for lg in self._loggers:
            lg.addHandler(self._h)
        try:            # FlexAttention warns once per process: re-arm it for this row
            from torch.nn.attention import flex_attention as FA
            FA._WARNINGS_SHOWN.discard("flex_attention_performance")
        except Exception:  # noqa: BLE001
            pass
        self._w = warnings.catch_warnings(record=True)
        self._rec = self._w.__enter__()
        warnings.simplefilter("always")
        return self

    def __exit__(self, *exc):
        self._w.__exit__(*exc)
        for lg in self._loggers:
            lg.removeHandler(self._h)
        self._cfg.__exit__(*exc)
        for w in self._rec:
            if EAGER_FLEX in str(w.message):
                self.problems.append("FlexAttention ran unfused (eager): " + EAGER_FLEX)
        for w in self._rec:     # pass the other warnings on
            if EAGER_FLEX not in str(w.message):
                warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
        self.problems = list(dict.fromkeys(self.problems))
        return False
