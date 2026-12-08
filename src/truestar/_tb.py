"""Shorter tracebacks for Truestar's own errors.

A shape error in a native function used to print after a traceback of eight frames, seven of them
inside Truestar; the useful part (the user's line, the excerpt and the fix) came last. ``boundary``
wraps a public entry point: when a Truestar error (one with a TS code, ``codes.CodedError``) leaves
it, the frames inside the truestar package are taken out of its traceback, so Python prints the
user's own frames and then the error. Exceptions of other kinds pass through untouched, and so do
all exceptions when ``TRUESTAR_TRACEBACK=1`` is set, which restores the full traceback.

Only the printed traceback changes: the exception object, its message, its attributes and its type
are the same, and nothing here runs on the success path but a ``try``.
"""

from __future__ import annotations

import functools
import os
from types import TracebackType
from typing import Callable, Optional, TypeVar

F = TypeVar("F", bound=Callable)

_PKG = os.path.dirname(os.path.abspath(__file__)) + os.sep
NOTE = "({n} Truestar frames hidden; set TRUESTAR_TRACEBACK=1 to show every frame)"


def full_tracebacks() -> bool:
    """True when ``TRUESTAR_TRACEBACK`` asks for every frame (any value but empty or 0)."""
    return os.environ.get("TRUESTAR_TRACEBACK", "").strip() not in ("", "0")


def _internal(tb: TracebackType) -> bool:
    name = tb.tb_frame.f_code.co_filename
    try:
        return os.path.abspath(name).startswith(_PKG)
    except (TypeError, ValueError):
        return False


def _trimmed(tb: Optional[TracebackType]):
    """(the traceback without frames inside the truestar package, how many were left out)."""
    kept, hidden = [], 0
    while tb is not None:
        if _internal(tb):
            hidden += 1
        else:
            kept.append(tb)
        tb = tb.tb_next
    if not hidden:
        return None, 0
    for a, b in zip(kept, kept[1:]):
        a.tb_next = b
    if kept:
        kept[-1].tb_next = None
    return (kept[0] if kept else None), hidden


def trim(err: BaseException) -> BaseException:
    """``err`` with Truestar's internal frames taken out of its traceback, and out of the tracebacks of
    the exceptions it was raised from or during; on Python 3.11 and newer a note says how many frames
    were hidden. Returns ``err`` itself.

    Args:
        err: an exception.
    Returns:
        the same exception.
    """
    seen = set()
    e: Optional[BaseException] = err
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        tb, hidden = _trimmed(e.__traceback__)
        if hidden:
            e.__traceback__ = tb
            if e is err:
                total = getattr(e, "_truestar_hidden_frames", 0) + hidden
                try:
                    e._truestar_hidden_frames = total
                except AttributeError:
                    pass
                if hasattr(e, "add_note"):            # Python 3.11 and newer
                    note = NOTE.format(n=total)
                    old = [n for n in getattr(e, "__notes__", ()) if n.endswith("to show every frame)")]
                    for n in old:
                        e.__notes__.remove(n)
                    e.add_note(note)
        e = e.__cause__ if e.__cause__ is not None else e.__context__
    return err


def _ours(err: BaseException) -> bool:
    from .codes import CodedError

    return isinstance(err, CodedError)


def boundary(fn: F) -> F:
    """Decorator for a public entry point: a Truestar error leaving it is raised again with
    Truestar's internal frames hidden (``trim``); ``TRUESTAR_TRACEBACK=1`` keeps every frame.

    Args:
        fn: the function or method.
    Returns:
        the wrapped function.
    """
    @functools.wraps(fn)
    def call(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception as err:
            if not _ours(err) or full_tracebacks():
                raise
            raise trim(err)  # Truestar's own frames are hidden: TRUESTAR_TRACEBACK=1 shows them all
    return call  # type: ignore[return-value]


__all__ = ["boundary", "trim", "full_tracebacks", "NOTE"]
