"""`truestar bugreport`: the facts a bug report needs, in one Markdown file to paste into an issue.

It holds the Truestar, Python and package versions, the platform, the TRUESTAR_* switches that are set
and the last error the command line hit (uncaught exceptions and usage errors are remembered in
``~/.cache/truestar/last_error.json``, or next to ``TRUESTAR_CACHE_DIR``). It never reads other
environment variables, never records command arguments (only the command word and option names), and
replaces the home directory and the user name in every string with ``~`` and ``<user>``. The default
run imports no torch; ``--backends`` adds the backends here (that imports torch).
"""

from __future__ import annotations

import datetime
import getpass
import json
import os
import platform
import re
import sys
import traceback
from typing import Any, Dict, List, Optional

PACKAGES = ("torch", "numpy", "triton", "onnx", "onnxruntime", "safetensors", "mcp", "jax", "transformers")
LAST_ERROR = "last_error.json"
MAX_MESSAGE = 2000
SECRET_NAME = re.compile(r"TOKEN|KEY|SECRET|PASS|AUTH|CREDENTIAL", re.IGNORECASE)


def state_dir() -> str:
    """Where the last error is kept: the parent of TRUESTAR_CACHE_DIR, else ``~/.cache/truestar``."""
    cache = os.environ.get("TRUESTAR_CACHE_DIR")
    if cache:
        return os.path.dirname(os.path.abspath(os.path.expanduser(cache)))
    return os.path.join(os.path.expanduser("~"), ".cache", "truestar")


def scrub(text: str) -> str:
    """``text`` with the home directory written as ``~`` and the user name as ``<user>``."""
    home = os.path.expanduser("~")
    out = str(text)
    if home and home not in ("~", "/"):
        for form in {home, home.replace("\\", "/"), home.replace("/", "\\")}:
            out = re.sub(re.escape(form), "~", out, flags=re.IGNORECASE)
    try:
        user = getpass.getuser()
    except Exception:  # noqa: BLE001 - no user name to hide
        user = ""
    if user and len(user) >= 3:
        out = re.sub(rf"(?<![A-Za-z0-9]){re.escape(user)}(?![A-Za-z0-9])", "<user>", out, flags=re.IGNORECASE)
    return out


def _command_words(argv: List[str]) -> List[str]:
    """The command word and the option names of ``argv``; values and file names are dropped."""
    argv = list(argv)
    words = argv[:1] if argv and not argv[0].startswith("-") else []
    words += [a.split("=", 1)[0] for a in argv if a.startswith("--")]
    return words


def remember(kind: str, message: str, argv: List[str], frames: Optional[List[str]] = None,
             code: Optional[str] = None) -> None:
    """Keep this error as the last one (best effort; a read only home is not an error)."""
    if code is None:
        m = re.search(r"\bTS\d{3,4}\b", message)
        code = m.group(0) if m else None
    rec = {"when": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "kind": kind, "code": code, "command": _command_words(argv),
           "message": scrub(message)[:MAX_MESSAGE], "frames": [scrub(f) for f in (frames or [])][-12:]}
    try:
        d = state_dir()
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, LAST_ERROR), "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=2)
    except OSError:
        pass


def remember_exception(exc: BaseException, argv: List[str]) -> None:
    """Keep an uncaught exception: its type, message and the Truestar frames (file within the package and
    line) that raised it."""
    pkg = os.path.dirname(os.path.abspath(__file__))
    frames = []
    for fr in traceback.extract_tb(exc.__traceback__):
        path = os.path.abspath(fr.filename)
        where = ("truestar/" + os.path.relpath(path, pkg).replace("\\", "/")
                 if path.startswith(pkg + os.sep) else os.path.basename(path))
        frames.append(f"{where}:{fr.lineno} in {fr.name}")
    remember("exception", f"{type(exc).__name__}: {exc}", argv, frames, getattr(exc, "code", None)
             if isinstance(getattr(exc, "code", None), str) else None)


def install_hook(argv: List[str]) -> None:
    """Remember an uncaught exception of this command line run, then report it as Python would."""
    previous = sys.excepthook

    def hook(etype, value, tb):
        if not issubclass(etype, (KeyboardInterrupt, SystemExit)):
            remember_exception(value, argv)
        previous(etype, value, tb)

    sys.excepthook = hook


def last_error() -> Optional[Dict[str, Any]]:
    """The remembered last error, or None."""
    try:
        with open(os.path.join(state_dir(), LAST_ERROR), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _version(name: str) -> Optional[str]:
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:  # noqa: BLE001 - not installed
        return None


def collect(backends: bool = False) -> Dict[str, Any]:
    """Everything the report holds, as a dict (strings scrubbed)."""
    from . import __version__
    from .switches import active

    doc: Dict[str, Any] = {
        "truestar": __version__,
        "python": sys.version.split()[0],
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": {p: v for p in PACKAGES if (v := _version(p)) is not None},
        "switches_set": {n: "<redacted>" if SECRET_NAME.search(n) else scrub(v)
                         for n, (v, _) in sorted(active().items())},
        "last_error": last_error(),
    }
    if backends:
        try:
            from .backends import available_backends

            doc["backends"] = [{"name": b.name, "description": scrub(b.description)} for b in available_backends()]
        except Exception as exc:  # noqa: BLE001 - the report must still be written
            doc["backends"] = f"could not list: {type(exc).__name__}: {scrub(str(exc))}"
    return doc


def render(doc: Dict[str, Any]) -> str:
    """The report as Markdown: a short summary and the full JSON."""
    err = doc.get("last_error")
    lines = ["## Truestar bug report", "",
             f"* truestar {doc['truestar']}, Python {doc['python']} ({doc['implementation']}), {doc['platform']}",
             "* packages: " + (", ".join(f"{k} {v}" for k, v in doc["packages"].items()) or "none found"),
             "* switches set: " + (", ".join(f"{k}={v}" for k, v in doc["switches_set"].items()) or "none"),
             "* last error: " + (f"{err.get('code') or err['kind']}: {err['message'][:200]}" if err else "none recorded"),
             "", "What I ran and what I expected: (please fill in)", "",
             "<details><summary>full report (JSON)</summary>", "", "```json",
             json.dumps(doc, indent=2, sort_keys=False), "```", "", "</details>", ""]
    return "\n".join(lines)


def run_cli(a) -> int:
    """``truestar bugreport``: write the report to ``a.output`` (or stdout with ``-o -``)."""
    text = render(collect(backends=a.backends))
    if a.output == "-":
        print(text)
        return 0
    with open(a.output, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"wrote {a.output}: check it, then paste it into the issue (nothing in it is sent anywhere)")
    return 0


def add_parser(sub) -> None:
    """Register ``truestar bugreport`` (no torch import)."""
    b = sub.add_parser("bugreport", help="write versions, platform, switches set and the last error to a "
                                         "Markdown file for an issue (no personal data, no environment secrets)")
    b.add_argument("-o", "--output", default="truestar-bugreport.md",
                   help="file to write (default truestar-bugreport.md); - prints to stdout")
    b.add_argument("--backends", action="store_true",
                   help="also list the backends here (imports torch, a few seconds)")
    b.set_defaults(format="text")
