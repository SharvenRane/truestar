"""The kernel set ID: one name for the code that decides the bits, and the one gate for bit settings.

Two installs compute the same bits only if they run the same numerics code with the same bit
affecting settings. This module names both with short strings a validation record can hold:

* ``id``: sha256 over the canonical list of per file digests of the bit deciding code of this
  install (``truestar/**``, except the modules listed in :data:`NOT_BITS`, which only report, sign,
  explain or wrap: the command line, the TS code tables, attestation, docs helpers). A ``.py`` file
  contributes the digest of its syntax tree with docstrings dropped, so comments, docstrings and
  formatting never move the ID; any other file (the prebuilt kernels under ``kernel/aotlib``)
  contributes the sha256 of its bytes. A module not listed in :data:`NOT_BITS` counts as bit
  deciding, so a new module moves the ID until it is classified.
* the gate, :func:`bit_settings`: the TRUESTAR_ switches that are set here to something other than
  their default and that docs/SWITCHES.md marks as changing the bits (``other`` or ``unproven``), and
  the TRUESTAR_ names that no table row knows (a typo, or a switch removed). It is the single place
  that answers "do the settings of this process change what the code computes".
* ``effective_id``: the ``id`` and the gate's settings hashed together. Two processes with equal
  effective IDs run the same numerics code with the same bit settings.

    from truestar import kernelset
    rec = kernelset.record()          # {"schema", "id", "effective_id", "settings", "unknown", ...}
    kernelset.gate(strict=True)       # TS2401 / TS2402 when a bit setting or an unknown name is set
    kernelset.check(rec)              # TS2400 when this install's code is not the recorded code

    truestar switches --id            # the same record as JSON
    truestar switches --id --strict   # exit 1 when the gate refuses

Nothing here runs unless called; importing it imports only the standard library and the switch
table. The ID is computed from the syntax tree of the running Python, so compare IDs made with the
same Python minor version (the record names it). Scope: the tuning cache's contents and the
installed torch, Triton and driver are not in the ID; the run manifest records those separately.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Tuple

from .switches import RENAMED, SWITCHES, harness

SCHEMA = "truestar.kernelset/1"
_DOMAIN = b"truestar.kernelset/1\x00"
_EFFECTIVE_DOMAIN = b"truestar.kernelset/1 effective\x00"

#: Paths under ``truestar/`` (a directory ends with ``/``) that cannot change what a program computes:
#: they report, sign, explain, package or drive other code. Everything else is bit deciding.
NOT_BITS: Tuple[str, ...] = (
    "__main__.py", "_commands.py", "_suggest.py", "agent.py", "agentlog.py", "bits.py", "bugreport.py", "cli.py",
    "code_fixes.py", "codes.py", "dayone.py", "edge_cli.py", "evalcert.py", "firstdiff.py",
    "kernelset.py", "manifest.py", "mcp_server.py", "migrate.py", "progress.py", "pytest_plugin.py",
    "report.py", "serve/receipt.py", "serve/receipt_scope.py", "stackrepro.py", "switches.py", "track.py",
    "attest/", "changepack/", "decisions/", "diag/", "gpuaudit/", "recdiff/", "referee/",
)

#: The switch table rows whose ``bits`` field says a setting can change the outputs.
BIT_CLASSES = ("other", "unproven")


class KernelSetError(ValueError):
    """The kernel set gate refused (TS2401, TS2402) or a record names other code (TS2400).

    Args:
        code: the TS code.
        message: what was refused and why.
    """

    def __init__(self, code: str, message: str):
        super().__init__(f"[{code}] {message}")
        self.code = code


# --------------------------------------------------------------------------------------------- digests

def _strip_docstrings(tree: ast.AST) -> None:
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                    and isinstance(body[0].value.value, str):
                node.body = body[1:] or [ast.Pass()]


def _canon(node: Any, out: List[str]) -> None:
    """A text form of a syntax tree that names every non empty field explicitly: unlike ``ast.dump``,
    whose defaults for empty fields differ between Python versions, it is fixed by the tree alone."""
    if isinstance(node, ast.AST):
        out.append(type(node).__name__)
        out.append("(")
        for name in node._fields:
            value = getattr(node, name, None)
            if value is None or value == []:
                continue
            out.append(name)
            out.append("=")
            _canon(value, out)
            out.append(",")
        out.append(")")
    elif isinstance(node, list):
        out.append("[")
        for v in node:
            _canon(v, out)
            out.append(",")
        out.append("]")
    else:
        out.append(type(node).__name__)
        out.append(":")
        out.append(repr(node))


def source_digest(text: str, name: str = "<source>") -> str:
    """sha256 of a Python source's syntax tree, docstrings dropped (comments and layout never count).

    Args:
        text: the source.
        name: a file name for syntax errors.

    Returns:
        64 hex digits.

    Example:
        from truestar.kernelset import source_digest
        assert source_digest("x = 1  # one") == source_digest('\"\"\"doc\"\"\"\\nx = (1)')
    """
    tree = ast.parse(text, filename=name)
    _strip_docstrings(tree)
    out: List[str] = []
    _canon(tree, out)
    return hashlib.sha256("".join(out).encode("utf-8")).hexdigest()


def package_root() -> str:
    """The directory of the installed ``truestar`` package."""
    return os.path.dirname(os.path.abspath(__file__))


def is_bit_path(rel: str) -> bool:
    """Whether a path relative to the package (forward slashes) is bit deciding code.

    Args:
        rel: for example ``kernel/verify.py``.

    Returns:
        False for a path under :data:`NOT_BITS`, True otherwise.
    """
    for p in NOT_BITS:
        if rel == p or (p.endswith("/") and rel.startswith(p)):
            return False
    return True


_FILE_CACHE: Dict[Tuple, str] = {}

#: How old a file's last change must be before its stat may stand for its content. A filesystem
#: stamps mtime and ctime at its own granularity (FAT 2 s; ext4 at the kernel tick: on E2B two same
#: size writes in a row kept the same st_mtime_ns 194 times of 200), so a rewrite inside that window
#: can leave every stat field as it was. A file changed less than this before it was read is hashed
#: again on every call (git's "racy" rule).
SETTLE_NS = 2_000_000_000


def stat_key(st: os.stat_result) -> Tuple[int, int, int, int, int]:
    """The stat fields a cached digest is keyed on: size, mtime, ctime, inode, device (in ns where
    the field has them). ctime catches a rewrite whose mtime was set back (utime moves ctime).

    Args:
        st: the os.stat result of the file.
    """
    return (st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino, st.st_dev)


def stat_settled(st: os.stat_result, read_at_ns: int) -> bool:
    """True when the file's last change (mtime and ctime) is more than SETTLE_NS before
    ``read_at_ns`` (a time.time_ns() taken before the file was read): any later write then gives
    another stat, so the stat may stand for the content read.

    Args:
        st: the os.stat result of the file.
        read_at_ns: time.time_ns() taken before the file was read.
    """
    return max(st.st_mtime_ns, st.st_ctime_ns) < read_at_ns - SETTLE_NS


def _file_digest(path: str, rel: str) -> str:
    t0 = time.time_ns()
    st = os.stat(path)
    key = (path,) + stat_key(st)
    got = _FILE_CACHE.get(key)
    if got is not None:
        return got
    with open(path, "rb") as f:
        data = f.read()
    if rel.endswith(".py"):
        got = "ast:" + source_digest(data.decode("utf-8"), path)
    else:
        if b"\0" not in data:
            # a text data file: CRLF and LF give one digest, so a Windows checkout (git autocrlf) and the
            # wheel name the same kernel set; a file with a NUL byte is binary and is hashed as it is
            data = data.replace(b"\r\n", b"\n")
        got = "raw:" + hashlib.sha256(data).hexdigest()
    # cache only a settled stat that did not move while the file was read; a fresh file is read again
    if stat_settled(st, t0) and stat_key(os.stat(path)) == key[1:]:
        _FILE_CACHE[key] = got
    return got


def parts(root: Optional[str] = None) -> Dict[str, str]:
    """{path relative to the package: digest} of every bit deciding file, sorted by path.

    Args:
        root: the package directory (default this install's).

    Returns:
        The digests (``ast:`` for Python sources, ``raw:`` for data files).
    """
    root = root or package_root()
    found: Dict[str, str] = {}
    for d, dirs, files in os.walk(root):
        dirs[:] = sorted(x for x in dirs if x != "__pycache__")
        for f in sorted(files):
            if f.endswith((".pyc", ".pyo")):
                continue
            path = os.path.join(d, f)
            rel = os.path.relpath(path, root).replace(os.sep, "/")
            if is_bit_path(rel):
                found[rel] = _file_digest(path, rel)
    return dict(sorted(found.items()))


def kernelset_id(root: Optional[str] = None, digests: Optional[Mapping[str, str]] = None) -> str:
    """The kernel set ID: sha256 of the canonical list of the bit deciding files and their digests.

    Args:
        root: the package directory (default this install's).
        digests: the :func:`parts` to hash, instead of reading ``root``.

    Returns:
        64 hex digits.
    """
    d = parts(root) if digests is None else dict(digests)
    h = hashlib.sha256(_DOMAIN)
    for rel in sorted(d):
        h.update(f"{rel}\x00{d[rel]}\n".encode("utf-8"))
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ gate

def _is_default(value: str, default: str) -> bool:
    v, dv = value.strip().lower(), default.strip().lower()
    return v == dv or (dv == "unset" and v == "")


def bit_settings(environ: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """The gate: which settings of this process can change the bits.

    Args:
        environ: the environment to read (default ``os.environ``).

    Returns:
        ``{"settings": {name: value}, "unknown": [names]}``: the set TRUESTAR_ switches whose table row
        says they change the outputs (``other`` or ``unproven``) and whose value is not the default,
        and the TRUESTAR_ names no table row knows. The benchmark harness's names
        (switches.harness) are neither: they are its bookkeeping, not switches.
    """
    env = os.environ if environ is None else environ
    settings: Dict[str, str] = {}
    unknown: List[str] = []
    for name in sorted(env):
        if not name.startswith("TRUESTAR_") or harness(name):
            continue
        sw = SWITCHES.get(name)
        if sw is None and name in RENAMED:  # an old name read as its new switch (no bits switch is renamed)
            continue
        if sw is None:
            unknown.append(name)
        elif sw.bits in BIT_CLASSES and not _is_default(env[name], sw.default):
            settings[name] = env[name]
    return {"settings": settings, "unknown": unknown}


def effective_id(kid: str, gate_state: Mapping[str, Any]) -> str:
    """sha256 of a kernel set ID and the gate's bit settings and unknown names.

    Args:
        kid: :func:`kernelset_id`.
        gate_state: :func:`bit_settings`.

    Returns:
        64 hex digits; equal to the hash of ``kid`` alone with no setting in the gate.
    """
    body = json.dumps({"id": kid, "settings": dict(gate_state.get("settings", {})),
                       "unknown": sorted(gate_state.get("unknown", []))}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(_EFFECTIVE_DOMAIN + body.encode("utf-8")).hexdigest()


def gate(environ: Optional[Mapping[str, str]] = None, strict: bool = False) -> Dict[str, Any]:
    """The gate's state; with ``strict``, refuse any bit setting or unknown TRUESTAR_ name.

    Args:
        environ: the environment to read (default ``os.environ``).
        strict: raise instead of reporting.

    Returns:
        :func:`bit_settings`.

    Raises:
        KernelSetError: TS2402 for an unknown TRUESTAR_ name, TS2401 for a bit setting (strict only).
    """
    st = bit_settings(environ)
    if strict and st["unknown"]:
        raise KernelSetError("TS2402", "the kernel set gate does not know " + ", ".join(st["unknown"])
                             + ": no row of docs/SWITCHES.md says what it does to the bits, so a run under it "
                               "cannot claim the default kernel set")
    if strict and st["settings"]:
        raise KernelSetError("TS2401", "bit affecting settings are set: "
                             + ", ".join(f"{k}={v}" for k, v in st["settings"].items())
                             + "; the outputs can differ from the default kernel set's (docs/SWITCHES.md)")
    return st


def record(environ: Optional[Mapping[str, str]] = None, root: Optional[str] = None) -> Dict[str, Any]:
    """The kernel set record a run manifest or a validation record holds.

    Args:
        environ: the environment the gate reads (default ``os.environ``).
        root: the package directory (default this install's).

    Returns:
        ``{"schema", "id", "effective_id", "python", "files", "settings", "unknown"}``.
    """
    d = parts(root)
    kid = kernelset_id(digests=d)
    st = bit_settings(environ)
    return {"schema": SCHEMA, "id": kid, "effective_id": effective_id(kid, st),
            "python": "%d.%d" % sys.version_info[:2], "files": len(d),
            "settings": st["settings"], "unknown": st["unknown"]}


def check(rec: Mapping[str, Any], root: Optional[str] = None,
          environ: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """Recompute this install's record and refuse when its code is not the recorded code.

    Args:
        rec: a :func:`record` (or a document holding its ``id``).
        root: the package directory (default this install's).
        environ: the environment the gate reads (default ``os.environ``).

    Returns:
        This install's record; its ``settings_differ`` is True when the code matches but the gate's
        settings do not (the effective IDs differ).

    Raises:
        KernelSetError: TS2400 when the IDs differ (or the record holds none).
    """
    now = record(environ, root)
    want = rec.get("id")
    if not isinstance(want, str) or len(want) != 64:
        raise KernelSetError("TS2400", "the record holds no kernel set ID (64 hex digits)")
    if want != now["id"]:
        why = ("" if rec.get("python") in (None, now["python"]) else
               f"; the record was made with Python {rec.get('python')}, this is {now['python']}, and the ID "
               f"is computed from that version's syntax trees")
        raise KernelSetError("TS2400", f"this install's kernel set is {now['id'][:16]}..., the record names "
                                       f"{want[:16]}...: the bit deciding code differs{why}")
    now["settings_differ"] = rec.get("effective_id") not in (None, now["effective_id"])
    return now
