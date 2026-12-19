"""A count of work this process has finished: a kernel compiled, a compiled program called, a meeting
of a parallel job reached. Nothing else and no imports, so the torch free runtime ticks it too.

A parallel job's heartbeat thread (truestar.parallel.devices) publishes it next to the heartbeat, so
a rank waiting for the others at a first step meeting can tell a rank that still works (its count
moves: a cold compile ticks once per kernel) from one that hangs (alive, its heartbeat beats, but the
count stands still for TRUESTAR_HANG_TIMEOUT seconds).

stage prints one line on stderr when slow work starts that a user would otherwise wait through
in silence (the first cold kernel compile of a process), once per process: on when stderr is a
terminal, TRUESTAR_LOG=info or debug always, off never. setup_logging sends the truestar loggers'
messages to stderr at the level TRUESTAR_LOG names. stdout is never written, so agent JSON stays one
document. Standard library only, imported inside the functions (switches.py is standard library too).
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


LEVELS = ("off", "info", "debug")


def log_level() -> str:
    """TRUESTAR_LOG: "off", "info", "debug", or "" when unset (or another value). The old name of the
    switch is read through truestar.switches.RENAMED for one release (1 is info, 0 is off)."""
    import os

    from .switches import renamed_value

    v = os.environ.get("TRUESTAR_LOG")
    if v is None:
        v = renamed_value("TRUESTAR_LOG") or ""
    v = v.strip().lower()
    return v if v in LEVELS else ""


def setup_logging() -> bool:
    """Send the truestar loggers (truestar.verify, truestar.serve) to stderr at the level TRUESTAR_LOG
    names (info or debug); nothing when it is unset or off. Called once by the command line. Returns
    whether a handler was attached."""
    level = log_level()
    if level not in ("info", "debug"):
        return False
    import logging
    import sys

    log = logging.getLogger("truestar")
    if any(getattr(h, "_truestar_log", False) for h in log.handlers):
        return False
    h = logging.StreamHandler(sys.stderr)
    h.setFormatter(logging.Formatter("truestar: %(name)s: %(message)s"))
    h._truestar_log = True
    log.addHandler(h)
    log.setLevel(logging.DEBUG if level == "debug" else logging.INFO)
    return True


def stage_enabled() -> bool:
    """Whether stage lines print: TRUESTAR_LOG=info or debug always, off never; unset, only when stderr is
    a terminal (a log file or a pipe stays quiet)."""
    import sys

    level = log_level()
    if level in ("info", "debug"):
        return True
    if level == "off":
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
