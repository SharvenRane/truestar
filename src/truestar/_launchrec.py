"""Where the kernel launches of one program call are noted while a program image is recorded.

A program image (truestar.compiler.image) holds the launch list of a verified call: every kernel
binary, its grid, block, shared memory and parameter bytes, with each pointer parameter named by the
buffer it points into. The Triton launch path (kernel/compiler.py, _lean_launch) calls ``triton``
on the recorder in ``REC[0]`` when one is set; the Lumen launches (lumen/driver.py, lumen/conv.py,
compiler/conv_bwd.py, all through the driver library's cuLaunchKernel) are seen by a wrapper the
recorder installs on that library function for the length of the recording. A launch the recorder
cannot describe refuses the image (``refuse``); a launch it never sees is found by the recording's
own check: the image, replayed on scratch memory filled with a pattern, must give the call's bits.
"""

from __future__ import annotations

from typing import Any, List, Optional

REC: List[Optional[Any]] = [None]


def refuse(why: str) -> None:
    """Refuse the image being recorded (no effect when none is)."""
    r = REC[0]
    if r is not None:
        r.refuse(why)
