"""Where the kernel binaries a program step launches are noted while a check collection runs.

A check receipt (truestar.compile_cache, Check receipts) holds the sha256 of every kernel binary the
verified call launched, and a later process reuses the receipt only when its own run launched
exactly those binaries. The launch paths (kernel/compiler.py for Triton kernels, lumen/driver.py
for Lumen cubins) add the digest of the binary they launch to ``SINK[0]`` when it is a set; the
compiled kernel's ``__call__`` points it at its check collection around its own launch only, so a
float64 reference or any other launch outside a program step is never counted.
"""

from __future__ import annotations

import hashlib
from typing import List, Optional

SINK: List[Optional[set]] = [None]


def digest_of(data) -> str:
    """sha256 (hex) of a binary image: bytes, or text (PTX) encoded as UTF-8."""
    if isinstance(data, str):
        data = data.encode()
    return hashlib.sha256(bytes(data)).hexdigest()


def triton_digest(k) -> Optional[str]:
    """The sha256 of a compiled Triton kernel's binary (``CompiledKernel.kernel``), kept on the
    object after the first time; None when the object carries no binary."""
    d = getattr(k, "_ts_bin_digest", None)
    if d is None:
        data = getattr(k, "kernel", None)
        if not isinstance(data, (bytes, bytearray, str)):
            return None
        d = "triton:" + digest_of(data)
        try:
            k._ts_bin_digest = d
        except AttributeError:
            pass
    return d
