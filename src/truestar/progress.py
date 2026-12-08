"""A count of work this process has finished: a kernel compiled, a compiled program called, a meeting
of a parallel job reached. Nothing else and no imports, so the torch free runtime ticks it too.

A parallel job's heartbeat thread (truestar.parallel.devices) publishes it next to the heartbeat, so
a rank waiting for the others at a first step meeting can tell a rank that still works (its count
moves: a cold compile ticks once per kernel) from one that hangs (alive, its heartbeat beats, but the
count stands still for TRUESTAR_HANG_TIMEOUT seconds).

stage prints one line on stderr when slow work starts that a user would otherwise wait through
in silence (the first cold kernel compile of a process), once per process: on when stderr is a
terminal, TRUESTAR_PROGRESS=1 always, 0 never. stdout is never written, so agent JSON stays one
document. Standard library only, imported inside the functions.
"""

_done = 0


def tick() -> None:
    """One more unit of finished work (an increment lost between threads changes nothing: only a
    count that stands still matters)."""
    global _done
    _done += 1


def done() -> int:
    """The count so far."""
    return _done


_said = set()


def stage_enabled() -> bool:
    """Whether stage lines print: TRUESTAR_PROGRESS=1 always, 0 never; unset, only when stderr is a
    terminal (a log file or a pipe stays quiet)."""
    import os
    import sys

    v = os.environ.get("TRUESTAR_PROGRESS", "").strip().lower()
    if v in ("1", "on", "true", "yes"):
        return True
    if v in ("0", "off", "false", "no"):
        return False
    try:
        return bool(sys.stderr is not None and sys.stderr.isatty())
    except (AttributeError, ValueError):
        return False


def stage(key: str, text: str) -> bool:
    """Print ``truestar: <text>`` on stderr once per process for ``key`` (a stage of slow work, such as
    the first cold kernel compile), when stage lines are on (``stage_enabled``). Never writes stdout.
    Returns whether the line was printed."""
    if key in _said or not stage_enabled():
        return False
    _said.add(key)
    import sys

    try:
        print(f"truestar: {text}", file=sys.stderr, flush=True)
    except (OSError, ValueError):
        return False
    return True
