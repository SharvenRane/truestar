"""The wire form of a weight sync (``Delta``) and of NumPy arrays inside JSON, for rollout servers.

A Delta travels as one byte string: the 8 byte magic ``TSWSYNC1``, a little endian uint32 length,
a UTF-8 JSON header, then the payload arrays back to back. The header names the trainer's digest,
the base digest, the policy version and per leaf its form and arrays (dtype, shape, byte offset,
byte length); every array is little endian. Decoding checks the magic, the header and that every
array lies inside the payload; a malformed message is refused with TS1832 (nothing is applied).

Arrays inside JSON (logprobs, packed masks, routes) are ``{"dtype", "shape", "b64"}`` with the raw
little endian bytes in base64, so a float64 logprob crosses the wire with its exact bits.
"""

from __future__ import annotations

import base64
import json
import struct
from typing import Any, Dict, Optional

import numpy as np

from .delta import Delta
from .version import PolicyError, PolicyVersion

MAGIC = b"TSWSYNC1"


def _le(a: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(a)
    return a.astype(a.dtype.newbyteorder("<"), copy=False)


def pack_delta(delta: Delta) -> bytes:
    """The wire bytes of a Delta.

    Args:
        delta: from ``DeltaSender.encode`` or ``full_delta``.
    Returns:
        bytes.
    """
    leaves, chunks, off = [], [], 0
    for name, (form, arrays) in delta.parts.items():
        specs = []
        for a in arrays:
            a = _le(a)
            raw = a.tobytes()
            specs.append({"dtype": a.dtype.str, "shape": list(a.shape), "offset": off, "nbytes": len(raw)})
            chunks.append(raw)
            off += len(raw)
        leaves.append({"name": name, "form": form, "arrays": specs})
    v = delta.version
    head = {"digest": delta.digest, "base": delta.base, "version": None if v is None else [int(v.step), v.digest],
            "nbytes": delta.nbytes, "full": delta.full, "forms": delta.forms, "leaves": leaves}
    hb = json.dumps(head, separators=(",", ":")).encode("utf-8")
    return MAGIC + struct.pack("<I", len(hb)) + hb + b"".join(chunks)


def unpack_delta(data: bytes) -> Delta:
    """A Delta from its wire bytes.

    Args:
        data: from ``pack_delta``.
    Returns:
        a Delta.
    Raises:
        TS1832: the bytes are not a weight sync message, or an array lies outside the payload (PolicyError).
    """
    def bad(why):
        return PolicyError("TS1832", f"malformed weight sync message: {why}; nothing was applied")
    if len(data) < 12 or data[:8] != MAGIC:
        raise bad("no TSWSYNC1 magic")
    (n,) = struct.unpack("<I", data[8:12])
    if 12 + n > len(data):
        raise bad("the header runs past the end")
    try:
        head = json.loads(data[12:12 + n].decode("utf-8"))
        body = memoryview(data)[12 + n:]
        parts = {}
        for leaf in head["leaves"]:
            arrays = []
            for s in leaf["arrays"]:
                o, k = int(s["offset"]), int(s["nbytes"])
                dt = np.dtype(s["dtype"])
                shape = tuple(int(x) for x in s["shape"])
                if o < 0 or k < 0 or o + k > len(body) or k != dt.itemsize * int(np.prod(shape, dtype=np.int64)):
                    raise bad(f"array of leaf {leaf['name']} lies outside the payload or has the wrong size")
                arrays.append(np.frombuffer(body[o:o + k], dtype=dt).reshape(shape).astype(dt.newbyteorder("="),
                                                                                           copy=True))
            parts[leaf["name"]] = (leaf["form"], tuple(arrays))
        v = head["version"]
        return Delta(parts, head["digest"], None if v is None else PolicyVersion(int(v[0]), str(v[1])),
                     int(head["nbytes"]), int(head["full"]), dict(head["forms"]), head["base"])
    except PolicyError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise bad(f"{type(exc).__name__}: {exc}") from None


def to_json(a: Optional[np.ndarray]) -> Optional[Dict[str, Any]]:
    """An array as ``{"dtype", "shape", "b64"}`` (raw little endian bytes in base64); None stays None.

    Args:
        a: a NumPy array, or None.
    """
    if a is None:
        return None
    a = _le(np.asarray(a))
    return {"dtype": a.dtype.str, "shape": list(a.shape), "b64": base64.b64encode(a.tobytes()).decode("ascii")}


def from_json(d: Optional[Dict[str, Any]]) -> Optional[np.ndarray]:
    """The inverse of ``to_json``: the same bits, in native byte order; None stays None.

    Args:
        d: a dict from ``to_json``, or None.
    """
    if d is None:
        return None
    dt = np.dtype(d["dtype"])
    a = np.frombuffer(base64.b64decode(d["b64"]), dtype=dt).reshape(tuple(int(x) for x in d["shape"]))
    return a.astype(dt.newbyteorder("="), copy=True)
