"""`truestar replay RUN --step N`: the command line side of truestar.spikes.replay (docs/SPIKES.md).

Exit codes: 0 no spike at that step, 1 a verdict (numerics, data, optimizer) or a replay that does
not reproduce the log, 2 usage error (TS697: not a run directory, missing checkpoint or batch) or a
refused file (TS1980 a pickle checkpoint without --allow-pickle, TS1985 a file changed after it was
written, TS1983 a value changed by the load).
"""

from __future__ import annotations

import contextlib
import json
import sys
from ..outflags import add_json_out as _add_json_out


def add_parser(sub) -> None:
    """Add the ``replay`` subcommand to the parser.

    Args:
        sub: the subparsers.
    """
    r = sub.add_parser("replay", help="replay a training step from a spike watch run directory and say whether a "
                                      "spike is numerics, data or the optimizer (docs/SPIKES.md)")
    r.add_argument("run", help="run directory written by truestar.spikes.SpikeWatch")
    r.add_argument("--step", type=int, required=True, help="the step to explain")
    r.add_argument("--spec", default=None, help="spec file (default: the one recorded in the run)")
    _add_json_out(r, help="also write the agent JSON here")
    r.add_argument("--format", choices=("text", "agent"), default="text",
                   help="text: a report for people; agent: one JSON document on stdout (docs/AGENT_INTERFACE.md)")
    r.add_argument("--allow-pickle", action="store_true",
                   help="read .pt checkpoints and batches of a run folder written before 0.5, in a separate "
                        "process; only for a folder you wrote (docs/SAFE_LOADING.md)")


def run(a) -> int:
    """Run ``truestar replay``: replay one step of a spike watch run and print the verdict.

    Args:
        a: the parsed arguments.

    Returns:
        0 when the verdict is none, 1 for a verdict, 2 (TS697, or the safe loading code TS1980, TS1983,
        TS1985) when the run cannot be replayed.
    """
    from ..agent import dumps, error_to_agent

    agent = a.format == "agent"
    quiet = contextlib.redirect_stdout(sys.stderr) if agent else contextlib.nullcontext()
    failure = rep = None
    code = "TS697"
    with quiet:
        from .replay import ReplayError, replay

        try:
            rep = replay(a.run, a.step, a.spec, allow_pickle=getattr(a, "allow_pickle", False))
        except (ReplayError, FileNotFoundError, ValueError) as exc:
            failure = str(exc)
            own = getattr(exc, "code", None)
            if isinstance(own, str) and len(own) == 6 and own.startswith("TS198"):
                code = own
    if failure is not None:
        if agent:
            doc = error_to_agent(code, failure)
            doc["command"] = "replay"
            print(dumps(doc))
        else:
            print(f"error [{code}]: {failure}", file=sys.stderr)
        return 2
    doc = rep.to_agent(a.run)
    print(dumps(doc) if agent else rep.to_text())
    if a.json_path:
        with open(a.json_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(doc, indent=2, allow_nan=False))
    return 0 if rep.verdict == "none" else 1
