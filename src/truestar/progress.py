"""A count of work this process has finished: a kernel compiled, a compiled program called, a meeting
of a parallel job reached. Nothing else and no imports, so the torch free runtime ticks it too.

A parallel job's heartbeat thread (truestar.parallel.devices) publishes it next to the heartbeat, so
a rank waiting for the others at a first step meeting can tell a rank that still works (its count
moves: a cold compile ticks once per kernel) from one that hangs (alive, its heartbeat beats, but the
count stands still for TRUESTAR_HANG_TIMEOUT seconds).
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
