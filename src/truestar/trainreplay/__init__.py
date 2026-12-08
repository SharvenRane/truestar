"""Training replay (docs/TRAIN_REPLAY.md): rewind, branch, exact replay, silent data
corruption by replay.

    from truestar.trainreplay import TrainReplay, diff
    tm = TrainReplay(trainer, "runs/a", snapshot_every=10)
    for x, y in loader:
        tm.step(x, y)
    tm.rewind(40)                       # the trainer is now exactly at the start of step 40
    rep = tm.replay()                   # rerun every recorded step, compare the bits: SDC check
    b = tm.branch("lr_half", 40, trainer=other_trainer)   # same state at step 40, one change
    for batch in tm.batches(40, 60):
        b.step(*batch)
    print(diff(tm, b).text())           # first divergent step, tensor and op

Truestar training steps are bitwise deterministic (same program, same inputs, same bits), so a
replayed step that does not reproduce its recorded state hash is either a fault in the recorded run
or in the machine replaying it; :meth:`TrainReplay.audit` tells the two apart by replaying twice.
:func:`challenge` replays k steps drawn from the journal's own chained hash (docs/ATTEST.md).
"""

from .challenge import ChallengeReport, challenge, head
from .machine import (AuditReport, Divergence, ReplayMismatch, ReplayReport, TrainReplay, diff,
                      state_sha)

__all__ = ["AuditReport", "ChallengeReport", "Divergence", "ReplayMismatch", "ReplayReport", "TrainReplay",
           "challenge", "diff", "head", "state_sha"]
