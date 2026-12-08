"""Compile errors of the native front end.

Every error carries the location in the user's own function (file, line, column, source line),
the op, the operand types and, where the fix is obvious, a suggestion. ``to_dict()`` gives the same
facts as plain JSON compatible data, so a coding agent can repair the code without parsing prose.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..ir.core import IRError, ShapeError, TensorType, UnsupportedOpError

SCHEMA = "truestar.frontend.error/1"


def _type_dict(t: Any) -> Dict[str, Any]:
    if isinstance(t, TensorType):
        return {"type": str(t), "dtype": str(t).split("[")[0], "shape": [str(d) for d in t.shape]}
    return {"type": str(t)}


class FrontendError(IRError):
    """Base class. ``code`` is a stable machine readable identifier of the kind; ``ts_code`` is the TS
    code (TS2173, TS023 for a call that does not fit the signature), which ``to_dict`` carries too.

    Args:
        message: what is wrong.
        code: a machine readable identifier that replaces the class default, or None (default).
        function: the name of the function being translated ("" by default).
        file: the source file ("" by default).
        line: the source line, or None (default).
        col: the source column, or None (default).
        source_line: the text of the source line ("" by default).
        op: the op involved, or None (default).
        operands: (name, value) pairs of the operands involved (default empty).
        suggestion: a fix to try, or None (default).
    """

    code = "frontend_error"
    ts_code = "TS2173"      # the TS code (docs/ERRORS.md); ``code`` stays the slug that names the kind

    def __init__(self, message: str, *, code: Optional[str] = None, function: str = "",
                 file: str = "", line: Optional[int] = None, col: Optional[int] = None,
                 source_line: str = "", op: Optional[str] = None,
                 operands: Sequence[Tuple[str, Any]] = (), suggestion: Optional[str] = None):
        if code:
            self.code = code
        self.message = message
        self.function = function
        self.file = file
        self.line = line
        self.col = col
        self.source_line = source_line
        self.op = op
        self.operands = list(operands)
        self.suggestion = suggestion
        Exception.__init__(self, self.to_text())

    # ShapeError compatible attributes
    @property
    def reason(self) -> str:
        """The message without location or fix hint (the name ShapeError uses)."""
        return self.message

    @property
    def source(self) -> str:
        """The same text as ``location()`` (the name ShapeError uses)."""
        return self.location()

    def location(self) -> str:
        """Where the error happened as text: ``file:line`` and, when known, ``in function``."""
        where = f"{self.file}:{self.line}" if self.line is not None else self.file
        return f"{where} in {self.function}" if self.function else where

    def to_text(self) -> str:
        """The error as multi line text: code and message, location, source line, operand types and the fix."""
        kind = self.code.replace("_", " ")
        head = f"{kind}"
        if self.op:
            head += f" in {self.op}"
        lines = [f"{head}: {self.message}", f"  at {self.location()}"]
        if self.source_line:
            lines.append(f"  {self.line} | {self.source_line.rstrip()}")
        for label, t in self.operands:
            lines.append(f"  {label}: {t}")
        if self.suggestion:
            # the specific fix is the printed fix: the code's generic row (codes.fix_line) is left out
            lines.append(f"  fix ({self.ts_code}): {self.suggestion.rstrip().rstrip('.')}. More: `truestar explain {self.ts_code}`")
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        """The error as a JSON compatible dict.

        Returns:
            A dict with schema, error (the class name), code, ts_code (the TS code), message, function, file,
            line, col, source_line, op,
            operands (name, type, dtype and shape of each) and suggestion.
        """
        return {
            "schema": SCHEMA,
            "error": type(self).__name__,
            "code": self.code,
            "ts_code": self.ts_code,
            "message": self.message,
            "function": self.function,
            "file": self.file,
            "line": self.line,
            "col": self.col,
            "source_line": self.source_line.strip(),
            "op": self.op,
            "operands": [dict(name=label, **_type_dict(t)) for label, t in self.operands],
            "suggestion": self.suggestion,
        }


class FrontendShapeError(FrontendError, ShapeError):
    """A shape or dtype mismatch found at compile time, before any data exists.

    Args:
        message: what is wrong; the keyword fields are those of FrontendError (code, function, file, line, col,
            source_line, op, operands, suggestion).
    """

    code = "shape_mismatch"


class UnsupportedConstructError(FrontendError, UnsupportedOpError):
    """Python the front end does not translate. Raised with the line, never skipped.

    Args:
        message: what is wrong; the keyword fields are those of FrontendError (code, function, file, line, col,
            source_line, op, operands, suggestion).
    """

    code = "unsupported_construct"


class FrontendNameError(FrontendError):
    """A name the front end cannot resolve while translating: undefined, or bound to a value it cannot use.

    Args:
        message: what is wrong; the keyword fields are those of FrontendError (code, function, file, line, col,
            source_line, op, operands, suggestion).
    """

    code = "undefined_name"


class StaticValueError(FrontendError):
    """A value that must be known at compile time is not (for example a branch on a symbolic dim).

    Args:
        message: what is wrong; the keyword fields are those of FrontendError (code, function, file, line, col,
            source_line, op, operands, suggestion).
    """

    code = "not_static"


class InputError(FrontendError, ShapeError):
    """Arguments passed to a compiled function do not match its typed signature.

    Args:
        message: what is wrong; the keyword fields are those of FrontendError (code, function, file, line, col,
            source_line, op, operands, suggestion).
    """

    code = "input_mismatch"
    ts_code = "TS023"


def to_dicts(errors: List[FrontendError]) -> List[Dict[str, Any]]:
    """Every error as a dict.

    Args:
        errors: the errors.
    """
    return [e.to_dict() for e in errors]
