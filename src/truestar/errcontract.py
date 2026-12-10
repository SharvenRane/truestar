"""Agent error contract v2: one JSON object per error (docs/ERROR_CONTRACT.md).

Every Truestar error that carries a TS code can be read as one dict with fixed fields, so an agent never
parses the message text:

    try:
        ...
    except Exception as e:
        from truestar.errcontract import error_dict
        doc = error_dict(e)        # or e.to_dict() on Truestar's own exceptions

``doc["code"]``, ``slug`` and ``severity`` come from the code table (``truestar.codes``), ``category`` and
``retryable`` from ``truestar.code_meta``, ``fix`` from ``truestar.code_fixes`` plus any edits the error
itself proposes, ``location`` from the error's own fields or its traceback. ``ERROR_SCHEMA`` is the JSON
schema of the object; docs/ERROR_CONTRACT.md prints it.

``render(err)`` lays the same object out for people: a title bar naming the slug and code, the message,
where it happened, expected against actual, the fix and the docs link. ``str(err)`` of Truestar's own
errors keeps its 0.4 form (message, then the fix line) unless ``TRUESTAR_ERROR_STYLE=framed``.
"""

from __future__ import annotations

import math
import os
import re
import textwrap
from typing import Any, Dict, List, Optional

from .codes import CODES, fix as _fix_text, ts_code_of

SCHEMA = "truestar.error/2"
DOCS_BASE = "https://sharvenrane.github.io/truestar/ERRORS/"
APPLICABILITY = ("machine", "review", "manual")
EDIT_KINDS = ("replace_text", "set_argument", "set_env", "run_command")
_PKG = os.path.dirname(os.path.abspath(__file__))
_FIX_SPLIT = "\n  fix (TS"
_CMD = re.compile(r"`(truestar [^`]+)`")
_MEAN = re.compile(r"'([^'\n]{1,80})'[^'\n]{0,80}?did you mean '([^'\n]{1,80})'\??(?!\s*,\s*')")

_NULLABLE_STR = {"type": ["string", "null"]}
ERROR_SCHEMA: Dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "truestar.error/2",
    "title": "Truestar error, contract v2",
    "type": "object",
    "additionalProperties": False,
    "required": ["schema", "code", "slug", "severity", "category", "message", "diagnosis", "location",
                 "expected", "actual", "fix", "retryable", "doc_url", "doc_path", "exception"],
    "properties": {
        "schema": {"const": SCHEMA},
        "code": {"type": "string", "pattern": "^TS[0-9]{3,4}$"},
        "slug": {"type": "string", "pattern": "^[a-z0-9_]+$"},
        "severity": {"enum": ["error", "warning", "info"]},
        "category": {"enum": ["numerics", "input", "unsupported", "environment", "placement", "resource",
                              "execution", "integrity", "internal", "report"]},
        "message": {"type": "string"},
        "diagnosis": {
            "type": "object", "additionalProperties": False, "required": ["summary", "detail", "meaning"],
            "properties": {"summary": {"type": "string"}, "detail": {"type": "array", "items": {"type": "string"}},
                           "meaning": {"type": "string"}}},
        "location": {
            "type": ["object", "null"], "additionalProperties": False,
            "required": ["file", "line", "function", "user_code", "op", "source"],
            "properties": {"file": _NULLABLE_STR, "line": {"type": ["integer", "null"]}, "function": _NULLABLE_STR,
                           "user_code": {"type": "boolean"}, "op": _NULLABLE_STR, "source": _NULLABLE_STR}},
        "expected": {},
        "actual": {},
        "fix": {
            "type": "object", "additionalProperties": False, "required": ["text", "applicability", "edits", "commands"],
            "properties": {
                "text": {"type": "string"},
                "applicability": {"enum": list(APPLICABILITY)},
                "edits": {"type": "array", "items": {
                    "type": "object", "required": ["kind"],
                    "properties": {"kind": {"enum": list(EDIT_KINDS)}, "file": _NULLABLE_STR,
                                   "line": {"type": ["integer", "null"]}, "old": {}, "new": {},
                                   "name": _NULLABLE_STR, "value": {}, "command": _NULLABLE_STR}}},
                "commands": {"type": "array", "items": {"type": "string"}}}},
        "retryable": {"type": "boolean"},
        "doc_url": {"type": "string"},
        "doc_path": {"type": "string"},
        "exception": _NULLABLE_STR,
    },
}


def meta(code: str):
    """(category, retryable) of a code (truestar.code_meta).

    Args:
        code: a TS code in CODES, a str.
    Returns:
        a tuple (category str, retryable bool).
    Raises:
        KeyError: the code is not in CODES.
    """
    from .code_meta import META
    if code not in CODES:
        raise KeyError(f"unknown truestar code {code!r}; `truestar codes` lists them all")
    return META.get(code, ("report" if CODES[code][0] == "info" else "numerics", False))


def _json_value(v: Any, depth: int = 0) -> Any:
    """A JSON safe copy: tensors and arrays become {dtype, shape} (plus the value of a single element),
    floats that are not finite become null, other objects their repr (300 characters at most)."""
    if v is None or isinstance(v, (bool, str)):
        return v
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if depth > 4:
        return repr(v)[:300]
    if isinstance(v, (list, tuple)):
        return [_json_value(x, depth + 1) for x in list(v)[:64]]
    if isinstance(v, dict):
        return {str(k): _json_value(x, depth + 1) for k, x in list(v.items())[:64]}
    shape, dtype = getattr(v, "shape", None), getattr(v, "dtype", None)
    if shape is not None and dtype is not None:
        out: Dict[str, Any] = {"dtype": str(dtype).replace("torch.", ""), "shape": [int(d) for d in shape]}
        try:
            if int(getattr(v, "numel", lambda: getattr(v, "size", 0))()) == 1:
                out["value"] = _json_value(v.item(), depth + 1)
        except Exception:  # noqa: BLE001 - a lazy or symbolic tensor: no value
            pass
        return out
    return repr(v)[:300]


def _location(err: Optional[BaseException]) -> Optional[Dict[str, Any]]:
    """Where the error happened: an explicit ``location`` dict on the error, else the innermost frame of
    its traceback outside the Truestar package (user code), else its innermost frame; plus the ``op`` and
    ``source`` the error names. None when nothing is known."""
    if err is None:
        return None
    own = getattr(err, "location", None)
    loc: Dict[str, Any] = {"file": None, "line": None, "function": None, "user_code": False, "op": None,
                           "source": None}
    if isinstance(own, dict):
        for k in ("file", "line", "function", "op", "source"):
            if own.get(k) is not None:
                loc[k] = own[k] if k == "line" else str(own[k])
        loc["user_code"] = bool(own.get("user_code", False))
    else:
        tb, frames = err.__traceback__, []
        while tb is not None:
            frames.append((tb.tb_frame.f_code.co_filename, tb.tb_lineno, tb.tb_frame.f_code.co_name))
            tb = tb.tb_next
        if frames:
            user = [f for f in frames if not os.path.abspath(f[0]).startswith(_PKG)]
            pick = user[-1] if user else frames[-1]
            loc.update(file=pick[0], line=int(pick[1]), function=pick[2], user_code=bool(user))
    op = getattr(err, "op", None)
    if isinstance(op, str) and loc["op"] is None:
        loc["op"] = op
    src = getattr(err, "source", None)
    if isinstance(src, str) and src and loc["source"] is None:
        loc["source"] = src
    if all(loc[k] is None for k in ("file", "op", "source")):
        return None
    return loc


def _message_of(err: Optional[BaseException], message: Optional[str]) -> str:
    if message is None:
        if err is None:
            return ""
        message = Exception.__str__(err) if err.args else ""
        if isinstance(err, KeyError) and len(err.args) == 1 and isinstance(err.args[0], str):
            message = err.args[0]
    return message.split(_FIX_SPLIT)[0].rstrip()


def _edits(err: Optional[BaseException], message: str) -> List[Dict[str, Any]]:
    """The edits the error proposes: its ``fix_edits`` attribute, else one ``replace_text`` edit for a
    message that names a single "did you mean" candidate."""
    own = getattr(err, "fix_edits", None) if err is not None else None
    if own:
        return [dict(_json_value(e)) for e in own if isinstance(e, dict) and e.get("kind") in EDIT_KINDS]
    m = _MEAN.search(message)
    if m and m.group(1) != m.group(2):
        return [{"kind": "replace_text", "old": m.group(1), "new": m.group(2)}]
    return []


def build(code: str, message: str = "", err: Optional[BaseException] = None, *,
          expected: Any = None, actual: Any = None, edits: Optional[List[Dict[str, Any]]] = None,
          applicability: Optional[str] = None) -> Dict[str, Any]:
    """The contract v2 object for ``code`` with ``message`` (and the exception it came from, if any).

    Args:
        code: a TS code, a str (normalized: ``ts10`` gives TS010).
        message: what happened, a str; a trailing fix line is dropped.
        err: the exception, default None (its traceback gives the location, its attributes the rest).
        expected: keyword, what was expected, JSON safe after conversion, default the error's ``expected``.
        actual: keyword, what was found, default the error's ``actual``.
        edits: keyword, proposed edits (see EDIT_KINDS), default those of the error or its message.
        applicability: keyword, "machine", "review" or "manual"; default "review" with edits, else "manual"
            (or the error's ``fix_applicability``).
    Returns:
        a dict matching ERROR_SCHEMA.
    Raises:
        KeyError: the code is not in CODES.
    Example:
        from truestar import errcontract

        d = errcontract.build("TS021", "argument --x: invalid choice: 'chek'; did you mean 'check'?")
        assert d["category"] == "input" and d["fix"]["edits"][0]["new"] == "check"
        assert d["doc_url"].endswith("#ts021") and d["retryable"] is False
    """
    from .codes import normalize
    code = normalize(code)
    if code not in CODES:
        raise KeyError(f"unknown truestar code {code!r}; `truestar codes` lists them all")
    sev, slug, meaning = CODES[code]
    category, retry = meta(code)
    msg = _message_of(err, message if message or err is None else None)
    lines = [ln for ln in msg.splitlines()]
    text = _fix_text(code)
    ed = edits if edits is not None else _edits(err, msg)
    ed = [dict(_json_value(e)) for e in ed]
    appl = applicability or (getattr(err, "fix_applicability", None) if err is not None else None)
    if appl not in APPLICABILITY:
        appl = "review" if ed else "manual"
    if err is not None and isinstance(getattr(err, "retryable", None), bool):
        retry = err.retryable
    return {
        "schema": SCHEMA,
        "code": code,
        "slug": slug,
        "severity": sev,
        "category": category,
        "message": msg,
        "diagnosis": {"summary": lines[0] if lines else "", "detail": lines[1:], "meaning": meaning},
        "location": _location(err),
        "expected": _json_value(expected if expected is not None else getattr(err, "expected", None)),
        "actual": _json_value(actual if actual is not None else getattr(err, "actual", None)),
        "fix": {"text": text, "applicability": appl, "edits": ed,
                "commands": list(dict.fromkeys(_CMD.findall(text)))},
        "retryable": bool(retry),
        "doc_url": f"{DOCS_BASE}#{code.lower()}",
        "doc_path": f"docs/ERRORS.md#{code.lower()}",
        "exception": type(err).__name__ if err is not None else None,
    }


def error_dict(err: BaseException, default_code: str = "TS021") -> Dict[str, Any]:
    """The contract v2 object of any exception: its TS code (``truestar.codes.ts_code_of``), else
    ``default_code``.

    Args:
        err: the exception.
        default_code: the code for an exception that carries none, default TS021 (usage error).
    Returns:
        a dict matching ERROR_SCHEMA.
    Example:
        from truestar import errcontract

        try:
            raise ValueError("[TS023] bad layer size")
        except ValueError as e:
            d = errcontract.error_dict(e)
        assert d["code"] == "TS023" and d["exception"] == "ValueError" and d["location"]["line"] > 0
    """
    return build(ts_code_of(err) or default_code, "", err)


def render(doc_or_err: Any) -> str:
    """The framed text form of an error (or of its contract dict): title bar, message, location,
    expected against actual, fix, docs.

    Args:
        doc_or_err: an exception or a dict from ``build`` / ``error_dict``.
    Returns:
        the text, a str.
    Example:
        from truestar import errcontract

        text = errcontract.render(errcontract.build("TS010", "output 0 diverged"))
        assert text.splitlines()[0].startswith("== DIVERGENCE ") and "TS010" in text.splitlines()[0]
    """
    d = doc_or_err if isinstance(doc_or_err, dict) else error_dict(doc_or_err)
    title = f"== {d['slug'].replace('_', ' ').upper()} "
    tail = f" {d['code']} {d['severity']}"
    out = [title + "=" * max(4, 78 - len(title) - len(tail)) + tail, "", d["message"] or d["diagnosis"]["meaning"]]
    loc = d.get("location")
    if loc:
        where = []
        if loc.get("file"):
            where.append(f"{loc['file']}:{loc['line']}" + (f" in {loc['function']}" if loc.get("function") else ""))
        if loc.get("op"):
            where.append(f"op {loc['op']}")
        if where:
            out += ["", "    at " + ", ".join(where)]
    if d.get("expected") is not None or d.get("actual") is not None:
        out += ["", f"    expected: {d['expected']}", f"    actual:   {d['actual']}"]
    out += [""] + textwrap.wrap("Fix: " + d["fix"]["text"], 100, subsequent_indent="     ")
    for e in d["fix"]["edits"]:
        if e.get("kind") == "replace_text":
            out.append(f"     {e.get('old')!r} -> {e.get('new')!r} ({d['fix']['applicability']})")
    out += [f"Docs: {d['doc_url']}" + ("   (retryable)" if d["retryable"] else "")]
    return "\n".join(out)


def framed() -> bool:
    """True when TRUESTAR_ERROR_STYLE=framed: ``str()`` of Truestar's errors is the framed text."""
    return os.environ.get("TRUESTAR_ERROR_STYLE", "").strip().lower() == "framed"


__all__ = ["SCHEMA", "ERROR_SCHEMA", "APPLICABILITY", "EDIT_KINDS", "build", "error_dict", "render", "meta",
           "framed"]
