"""One lock for every change Truestar makes to PyTorch's process wide TF32 flags.

``torch.backends.cuda.matmul.allow_tf32`` and ``torch.backends.cudnn.allow_tf32`` are process wide.
Truestar sets them for a short window in a few places (an independent float32 reference run that
matches the program's own TF32 choice, a library convolution of a program compiled without TF32,
the float32 bound of the float64 emulation) and restores them after. Without a lock a second thread
in that window read the flipped flags: its compiled call that follows PyTorch's setting
(``allow_tf32=None``) picked the other thread's precision, and its own float32 reference ran with the
wrong one.

Contract: every Truestar change of the flags runs inside ``tf32_flags(...)``, which holds ``TF32_LOCK``
(reentrant) for the whole window and restores the previous values in ``finally``; every Truestar read
of PyTorch's TF32 setting (``compiler.runtime.torch_allows_tf32``) holds the lock too, so it waits out a
window and reads the user's own setting. User code that sets or reads the flags itself is outside the
lock unless it takes ``TF32_LOCK``.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from typing import Iterator, Optional

TF32_LOCK = threading.RLock()


@contextmanager
def tf32_flags(matmul: Optional[bool] = None, cudnn: Optional[bool] = None) -> Iterator[None]:
    """Hold ``TF32_LOCK`` and set the CUDA matmul and cuDNN TF32 flags given (None leaves one as it is);
    the previous values come back when the block ends, also on an exception."""
    import torch

    with TF32_LOCK:
        m, c = torch.backends.cuda.matmul, torch.backends.cudnn
        saved = (m.allow_tf32, c.allow_tf32)
        try:
            if matmul is not None and m.allow_tf32 != matmul:
                m.allow_tf32 = matmul
            if cudnn is not None and c.allow_tf32 != cudnn:
                c.allow_tf32 = cudnn
            yield
        finally:
            if (m.allow_tf32, c.allow_tf32) != saved:
                m.allow_tf32, c.allow_tf32 = saved
