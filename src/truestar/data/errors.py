"""Error codes of the data loader and the checkpoint format (TS1380 to TS1389), replica checkpoints
and the stream loader (TS1700 to TS1704), checkpoint canaries (TS1951, TS1952).

The codes live in ``truestar.codes.CODES`` with their rows in docs/AGENT_INTERFACE.md;
``DATA_CODES`` is the view of that range. Every error raised by ``truestar.data`` and by checkpoint
loading carries one of these codes in ``.code`` and starts its message with it.
"""

from __future__ import annotations

from typing import Dict, Tuple

from ..codes import CODES
from ..ir.core import IRError

# code: (severity, slug, one line meaning), the TS1380 to TS1389 range of codes.CODES
DATA_CODES: Dict[str, Tuple[str, str, str]] = {c: CODES[c] for c in (f"TS{i}" for i in range(1380, 1390))}
# replica checkpoints and the stream loader
DATA_CODES.update({c: CODES[c] for c in (f"TS{i}" for i in range(1700, 1705))})
# checkpoint canaries (train.Trainer.save(..., canary=) and load(..., check_canary=True))
DATA_CODES.update({c: CODES[c] for c in ("TS1951", "TS1952")})


class DataError(IRError):
    """An error of the data loader or the checkpoint format, with its code in ``.code``.

    Args:
        code: a data code from the TS1380 to TS1389 or TS1700 to TS1704 range (str).
        message: detail text (str).
    Raises:
        ValueError: when ``code`` is not a data code.
    Example:
        from truestar.data import ArraySource, DataError

        try:
            ArraySource([1, 2, 3], [1, 2])
        except DataError as e:
            assert e.code == "TS1381"
            print(e.code)
        else:
            raise AssertionError("arrays of different lengths must be refused")
    """

    def __init__(self, code: str, message: str):
        if code not in DATA_CODES:
            raise ValueError(f"[TS1810] unknown data code {code}")
        self.code = code
        self.slug = DATA_CODES[code][1]
        self.detail = message
        super().__init__(f"{code} {self.slug}: {message}")

    def __reduce__(self):  # picklable across worker processes
        return (DataError, (self.code, self.detail))


def raise_(code: str, message: str):
    """Raise a ``DataError``.

    Args:
        code: the data code.
        message: the detail.

    Raises:
        DataError: always.
    """
    raise DataError(code, message)
