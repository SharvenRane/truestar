"""truestar.live: exact redundancy at run time (docs/LIVE.md).

    from truestar.live import LiveGuard, LivePolicy

    step = LiveGuard(step, policy=LivePolicy(rate=0.1, seed=7))   # re-run 10% of calls, compare bits

A Truestar program has one set of output bits, so re-executing a call (on the same lane, another
thread count, another device or another process) and comparing bit for bit is an exact fault check
with no threshold. Opt in: nothing here runs unless a guard or a lockstep is created.
"""

from .bits import BitDifference, LiveTreeError, compare, device_digest, host_bytes, leaves, seal
from .drill import flip_bit, with_bit_flip
from .guard import (Detection, LiveAlarm, LiveGuard, LiveInputsMutatedError, LiveLaneFencedError,
                    LiveMismatchError, LivePolicy, LivePolicyError, LiveStats, live)
from .lockstep import Lockstep, LockstepMismatchError, LockstepStats, LockstepVerdict

__all__ = [
    "BitDifference", "LiveTreeError", "compare", "device_digest", "host_bytes", "leaves", "seal",
    "flip_bit", "with_bit_flip",
    "Detection", "LiveAlarm", "LiveGuard", "LiveInputsMutatedError", "LiveLaneFencedError", "LiveMismatchError",
    "LivePolicy", "LivePolicyError", "LiveStats", "live",
    "Lockstep", "LockstepMismatchError", "LockstepStats", "LockstepVerdict",
]
