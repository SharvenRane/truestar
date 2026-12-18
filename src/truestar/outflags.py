"""One output vocabulary for every command (docs/CLI.md, Output flags).

* ``--format text|json|agent|auto`` picks what stdout holds. ``json`` and ``agent`` name the same machine
  output on a command that has one of them (a command that always had both, such as ``truestar diff``,
  keeps both meanings: ``json`` the full report, ``agent`` the versioned envelope). ``auto`` picks the
  machine output when stdout is not a terminal and the text report when it is.
* ``--json-out PATH`` writes the JSON report to a file. Its old spelling ``--json PATH`` keeps working
  for this release and prints one warning line on stderr (TS2720) naming the new flag.
* ``TRUESTAR_FORMAT`` (text, json, agent or auto) sets the default of every ``--format``.

Standard library only, so building the parser stays torch free.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Callable, Optional, Sequence, Tuple

JSON_OUT = "--json-out"
OLD_JSON = "--json"
RENAMED_CODE = "TS2720"
FORMAT_WORDS = ("text", "json", "agent", "auto")


def stdout_is_terminal() -> bool:
    """Whether stdout is an interactive terminal (False for a pipe, a file or a closed stream)."""
    try:
        return bool(sys.stdout is not None and sys.stdout.isatty())
    except (AttributeError, ValueError):
        return False


def renamed_warning(old: str, new: str) -> str:
    """The one line a renamed spelling prints on stderr.

    Args:
        old: the old spelling (a flag or a switch name).
        new: the spelling that replaces it.

    Returns:
        The line, without a newline.

    Example:
        from truestar.outflags import renamed_warning

        assert renamed_warning("--json", "--json-out").startswith("truestar: warning [TS2720]: --json is renamed")
    """
    return (f"truestar: warning [{RENAMED_CODE}]: {old} is renamed {new}; {old} still works in this release "
            "and is removed in the next one")


class _JsonOut(argparse.Action):
    """Stores the path; warns once on stderr when the old ``--json`` spelling was typed."""

    def __call__(self, parser, namespace, values, option_string=None):
        if option_string == OLD_JSON:
            print(renamed_warning(OLD_JSON, JSON_OUT), file=sys.stderr)
        setattr(namespace, self.dest, values)


def add_json_out(parser: argparse.ArgumentParser, help: str = "also write the JSON report here",
                 dest: str = "json_path") -> argparse.Action:
    """Add ``--json-out PATH`` (and the old ``--json PATH``, warned) to a command.

    Args:
        parser: the command's parser.
        help: the help text.
        dest: the attribute the path is stored in (default ``json_path``).

    Returns:
        The argparse action.

    Example:
        import argparse
        from truestar.outflags import add_json_out

        p = argparse.ArgumentParser()
        add_json_out(p)
        assert p.parse_args(["--json-out", "r.json"]).json_path == "r.json"
    """
    return parser.add_argument(JSON_OUT, OLD_JSON, dest=dest, default=None, metavar="PATH", action=_JsonOut,
                               help=f"{help} (--json is the old spelling, removed in the next release)")


def env_format() -> str:
    """TRUESTAR_FORMAT: text, json, agent or auto; unset or another value gives "" (another value warns
    once on stderr)."""
    v = os.environ.get("TRUESTAR_FORMAT", "").strip().lower()
    if v == "" or v in FORMAT_WORDS:
        return v
    if not _WARNED:
        _WARNED.append(v)
        print(f"truestar: warning: TRUESTAR_FORMAT={v!r} is not text, json, agent or auto; ignored",
              file=sys.stderr)
    return ""


_WARNED: list = []


def machine_wanted(argv: Sequence[str]) -> bool:
    """Whether a command line asks for machine output on stdout: ``--format json`` or ``agent``,
    ``--format auto`` off a terminal, or the same through TRUESTAR_FORMAT when no --format is given.
    Used before parsing succeeds (a usage error still answers in JSON)."""
    argv = list(argv)
    word: Optional[str] = None
    for i, a in enumerate(argv):
        if a.startswith("--format="):
            word = a.split("=", 1)[1]
            break
        if a == "--format":
            word = argv[i + 1] if i + 1 < len(argv) else ""
            break
    if word is None:
        word = env_format()
    if word == "auto":
        return not stdout_is_terminal()
    return word in ("json", "agent")


def _converter(choices: Tuple[str, ...]) -> Tuple[Callable[[str], str], Tuple[str, ...]]:
    """The type function of one --format action and the words it accepts."""
    machine = "agent" if "agent" in choices else "json"
    alias = {}
    if "agent" in choices and "json" not in choices:
        alias["json"] = "agent"
    if "json" in choices and "agent" not in choices:
        alias["agent"] = "json"

    def convert(word: str) -> str:
        w = str(word).strip().lower()
        if w == "auto":
            return "text" if stdout_is_terminal() else machine
        return alias.get(w, w)

    words = tuple(choices) + tuple(w for w in ("json", "agent") if w in alias) + ("auto",)
    return convert, words


def unify(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Give every ``--format`` in a parser tree the shared vocabulary: json and agent as aliases where a
    command has one of them, ``auto``, and TRUESTAR_FORMAT as the default (an explicit --format wins).

    Args:
        parser: the top level parser; subcommands are reached through their subparsers.

    Returns:
        The same parser.
    """
    env = env_format()
    stack, seen = [parser], set()
    while stack:
        p = stack.pop()
        if id(p) in seen:
            continue
        seen.add(id(p))
        for act in p._actions:
            if isinstance(act, argparse._SubParsersAction):
                stack.extend(act.choices.values())
                continue
            if act.dest != "format" or not act.choices or getattr(act, "_vocab", False):
                continue
            choices = tuple(act.choices)
            if "agent" not in choices and "json" not in choices:
                continue
            act.type, words = _converter(choices)
            act.choices = words  # a converted value is one of the command's own words, so it is in here too
            act._vocab = True
            if env in ("json", "agent", "auto"):
                act.default = env
            elif env == "text":
                act.default = "text"
    return parser
