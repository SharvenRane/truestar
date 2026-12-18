"""Write the command line reference (docs/CLI.md) from the argparse parser of `truestar`.

    PYTHONPATH=src python scripts/gen_cli_reference.py           # write docs/CLI.md
    PYTHONPATH=src python scripts/gen_cli_reference.py --check   # exit 1 when the page is stale

Every subcommand of `truestar` (and every subcommand under it, such as `bits record`) gets a
section with its usage line, its help and description, and a table of its arguments: each
positional and option with its metavar, choices, default and help text as the parser holds them.
tests/test_cli_reference.py fails when the committed page differs from what this script writes,
when a subcommand has no section and when an option has no help text.

Defaults that are not a plain number, string or boolean, and string defaults that look like a
path on this machine, are written as `(computed)`, so the same source gives the same page on every
machine. The usage lines are built and wrapped here at a fixed width, not by argparse, whose
format differs between Python versions.
"""

import argparse
import os
import re
import sys
import textwrap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
OUT = os.path.join(ROOT, "docs", "CLI.md")
WIDTH = 100

_PATHLIKE = re.compile(r"(^/|^[A-Za-z]:[\\/]|^~|[\\/]home[\\/]|[\\/]Users[\\/]|site-packages)")


def _parser():
    from truestar import cli

    return cli._build_parser()


def _subactions(parser):
    return [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]


def commands(parser=None, prefix="truestar"):
    """[(full name, parser, one line help)] for every subcommand, depth first, in parser order."""
    parser = parser or _parser()
    out = []
    for sub in _subactions(parser):
        helps = {a.dest: (a.help or "") for a in sub._choices_actions}
        seen = set()
        for name, p in sub.choices.items():
            if id(p) in seen:                                  # an alias of a command already listed
                continue
            seen.add(id(p))
            full = f"{prefix} {name}"
            out.append((full, p, helps.get(name, "")))
            out += commands(p, full)
    return out


def _default(action):
    d = action.default
    if d is None or d is argparse.SUPPRESS or isinstance(action, (argparse._StoreTrueAction,
                                                                   argparse._StoreFalseAction,
                                                                   argparse._HelpAction)):
        return ""
    if isinstance(d, bool) or isinstance(d, (int, float)):
        return f"`{d}`"
    if isinstance(d, str):
        if not d or _PATHLIKE.search(d):
            return "(computed)" if d else ""
        return f"`{d}`"
    if isinstance(d, (list, tuple)) and all(isinstance(x, (int, float, str)) for x in d):
        if any(isinstance(x, str) and _PATHLIKE.search(x) for x in d):
            return "(computed)"
        return "`" + ",".join(str(x) for x in d) + "`" if d else ""
    return "(computed)"


def _help(action):
    text = action.help or ""
    if text is argparse.SUPPRESS:
        return None
    if "%" in text:
        params = dict(vars(action), prog="truestar")
        for k, v in list(params.items()):
            if v is argparse.SUPPRESS:
                params[k] = None
        if isinstance(params.get("choices"), (list, tuple, dict)):
            params["choices"] = ", ".join(map(str, params["choices"]))
        if isinstance(params.get("default"), str) and _PATHLIKE.search(params["default"]):
            params["default"] = "(computed)"
        try:
            text = text % params
        except (KeyError, TypeError, ValueError):
            pass
    return " ".join(text.split())


def _cell(text):
    return str(text).replace("|", "\\|").replace("\n", " ")


def arguments(parser):
    """[(names, kind, choices, default, help)] for every argument of one parser, --help left out."""
    rows = []
    for a in parser._actions:
        if isinstance(a, (argparse._HelpAction, argparse._SubParsersAction)):
            continue
        h = _help(a)
        if h is None:
            continue
        if a.option_strings:
            names = ", ".join(a.option_strings)
            if a.nargs == 0:
                kind = "flag"
            else:
                kind = a.metavar if isinstance(a.metavar, str) else a.dest.upper()
        else:
            names = a.metavar if isinstance(a.metavar, str) else a.dest
            kind = "positional" + ("" if a.nargs in (None, 1) else f", nargs {a.nargs}")
        choices = ", ".join(str(c) for c in a.choices) if a.choices and not isinstance(a.choices, dict) else ""
        rows.append((names, kind, choices, _default(a), h))
    return rows


def _metavar(a):
    if isinstance(a.metavar, str):
        return a.metavar
    if a.choices and not isinstance(a.choices, dict):
        return "{" + ",".join(str(c) for c in a.choices) + "}"
    return a.dest.upper() if a.option_strings else a.dest


def _usage(parser, full):
    """The usage line, built here (not by argparse, whose wrapping differs between Python versions)."""
    parts, positionals = [], []
    for a in parser._actions:
        if isinstance(a, argparse._HelpAction):
            parts.append("[-h]")
            continue
        if a.help is argparse.SUPPRESS:
            continue
        if isinstance(a, argparse._SubParsersAction):
            positionals.append("{" + ",".join(a.choices) + "} ...")
            continue
        mv = _metavar(a)
        if a.option_strings:
            word = a.option_strings[0] if a.nargs == 0 else f"{a.option_strings[0]} {mv}"
            if a.nargs in ("*", "?") and a.nargs != 0:
                word = f"{a.option_strings[0]} [{mv}{' ...' if a.nargs == '*' else ''}]"
            elif a.nargs == "+":
                word = f"{a.option_strings[0]} {mv} [{mv} ...]"
            parts.append(word if a.required else f"[{word}]")
        else:
            positionals.append({"?": f"[{mv}]", "*": f"[{mv} ...]", "+": f"{mv} [{mv} ...]"}.get(a.nargs, mv))
    head = f"usage: {full}"
    words = [w.replace(" ", "\0") for w in parts + positionals]      # one part never breaks over lines
    text = textwrap.fill(" ".join(words), width=WIDTH, initial_indent=head + " ",
                         subsequent_indent=" " * (len(head) + 1), break_on_hyphens=False,
                         break_long_words=False) if words else head
    return text.replace("\0", " ")


def _anchor(name):
    return re.sub(r"[^a-z0-9 _-]", "", name.lower()).replace(" ", "-")


def render():
    """The text of docs/CLI.md."""
    root = _parser()
    cmds = commands(root)
    lines = ["# Command line reference", "",
             "Generated by `scripts/gen_cli_reference.py` from the argparse parser of `truestar`; do not",
             "edit by hand. `tests/test_cli_reference.py` fails when this page differs from the parser,",
             "so every flag below is one the command takes today. The guides that use each command are",
             "listed in [index.md](index.md#commands); the Python API is in the",
             "[API reference](api/index.md). Exit codes: 0 clean, 1 a finding, 2 a usage error",
             "([AGENT_INTERFACE.md](AGENT_INTERFACE.md)).", "",
             "## Output flags", "",
             "`--format text|json` picks what stdout holds on every command that reports. `agent` is the same",
             "as `json` on a command that had one of the two (on `fix`, `diff` and `splice`, which always had",
             "both, `json` stays the full report and `agent` the versioned envelope). `auto` prints the JSON",
             "when stdout is not a terminal and the text report when it is. `TRUESTAR_FORMAT` (text, json,",
             "agent or auto) sets the default of every `--format`; an explicit flag wins.",
             "`--json-out PATH` also writes the JSON report to a file. Its old spelling `--json PATH` works",
             "in this release with one warning line on stderr (TS2720) and is removed in the next one.", "",
             "## Sandbox profile", "",
             "`truestar --sandbox COMMAND ...` runs one command the way an agent sandbox expects: a network",
             "connection or name lookup to another machine is refused (TS2721), every output path on the",
             "command line must lie inside the working directory (TS2721), the compile caches move to",
             "`.truestar/cache` in the working directory, a GPU request is refused (TS2721) and GPUs are",
             "hidden, and the command stops after 900 s of wall clock (TS2722, exit code 2;",
             "`--sandbox=SECONDS` sets another cap). The network guard holds for the Truestar process; a",
             "child process it starts gets the cache and GPU settings only.", "",
             f"{len(cmds)} commands, {sum(len(arguments(p)) for _, p, _ in cmds)} arguments.", "",
             "| command | what it does |", "|---|---|"]
    for full, _, h in cmds:
        lines.append(f"| [`{full}`](#{_anchor(full)}) | {_cell(' '.join(h.split()))} |")
    lines.append("")
    for full, p, h in cmds:
        lines += [f"## {full}", ""]
        about = " ".join((p.description or h or "").split())
        if about:
            lines += [_cell(about), ""]
        usage = _usage(p, full)
        lines += ["```text", usage, "```", ""]
        rows = arguments(p)
        if rows:
            lines += ["| argument | takes | choices | default | help |", "|---|---|---|---|---|"]
            for names, kind, choices, default, hh in rows:
                lines.append(f"| `{_cell(names)}` | {_cell(kind)} | {_cell(choices)} | {default} | {_cell(hh)} |")
            lines.append("")
        subs = [c for c in cmds if c[0].startswith(full + " ") and c[0].count(" ") == full.count(" ") + 1]
        if subs:
            lines.append("Subcommands: " + ", ".join(f"[`{c[0]}`](#{_anchor(c[0])})" for c in subs) + ".")
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _shown(path):
    """path relative to the checkout when it is on the same drive, else as given (a Windows temp folder
    on C: next to a checkout on D: has no relative path)."""
    try:
        return os.path.relpath(path, ROOT)
    except ValueError:
        return path


def problems(out=OUT):
    """Every reason the committed page is not what this script writes, as strings."""
    found = []
    text = render()
    if not os.path.isfile(out):
        return [f"missing page {_shown(out)}"]
    with open(out, encoding="utf-8", newline="") as f:
        if f.read().replace("\r\n", "\n") != text:
            found.append(f"stale page {_shown(out)}")
    return found


def undocumented():
    """[(command, option)] for every argument whose help text is empty."""
    return [(full, names) for full, p, _ in commands() for names, _, _, _, h in arguments(p) if not h]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="exit 1 when docs/CLI.md is stale")
    args = ap.parse_args(argv)
    if args.check:
        found = problems()
        for p in found:
            print(p)
        if found:
            print("run: PYTHONPATH=src python scripts/gen_cli_reference.py")
        return 1 if found else 0
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write(render())
    print(f"wrote {os.path.relpath(OUT, ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
