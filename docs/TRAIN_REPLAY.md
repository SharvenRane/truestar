# Training replay (`truestar.trainreplay`)

Written 2026-11-30. Code: `src/truestar/trainreplay/`; tests
`tests/test_trainreplay.py`.

Truestar training steps are bitwise deterministic: the same step program on the same inputs gives
the same bits. The recorder records a run so any step can be rewound to, replayed exactly or
branched, and a step that does not replay is a fault.

```python
import torch
from torch.export import Dim
from truestar import ir, train as T
from truestar.trainreplay import TrainReplay, diff

torch.manual_seed(0)
model = torch.nn.Sequential(torch.nn.Linear(6, 16), torch.nn.Tanh(), torch.nn.Linear(16, 3)).double().eval()
prog = ir.import_module(model, (torch.randn(2, 6, dtype=torch.float64),), dynamic_shapes=({0: Dim("B", max=64)},))
trainer = T.Trainer(T.build_train_step(prog, T.MSE(), T.AdamW(1e-2), model), lr=1e-2)
trainer_with_half_lr = T.Trainer(T.build_train_step(prog, T.MSE(), T.AdamW(1e-2), model), lr=5e-3)
loader = [(torch.randn(8, 6, dtype=torch.float64), torch.randn(8, 3, dtype=torch.float64)) for _ in range(60)]

tm = TrainReplay(trainer, "runs/a", snapshot_every=10)     # a truestar.train.Trainer
for x, y in loader:
    tm.step(x, y)
tm.rewind(40)                     # trainer exactly at the start of step 40 (replayed and checked)
print(tm.replay().text())         # rerun every step from the snapshots, compare bits
print(tm.audit().text())          # classify each mismatch: recorded run, replay machine, transient
b = tm.branch("lr_half", 40, trainer=trainer_with_half_lr)
for batch in tm.batches(40, 60):
    b.step(*batch)
print(diff(tm, b).text())         # first divergent step, the inputs and first op that differ
```

Storage: batches and snapshots are content addressed, zlib compressed blobs (`blobs/`, shared by
every branch); per branch a `log.jsonl` (per step: batch hash, learning rate, loss and gradient
norm as exact float hex, state sha256) and `snaps.jsonl`. A snapshot is the trainer checkpoint
(params, optimizer state, step, history, seed); every `full_every`-th is whole, the others a byte
XOR against the previous one, both split into byte planes before compression. On float64 AdamW
state the deltas save little (low mantissa bits are noise); `tests/test_trainreplay.py` prints the
measured ratio.

* **rewind(step)**: restore the nearest snapshot, replay the recorded batches up to the step,
  checking each replayed step's loss, gradient norm and state hash; `ReplayMismatch` names the
  first step that does not reproduce.
* **replay()**: every segment between snapshots from its own snapshot, so a fault is localized to
  its segment and later segments are still checked; `executor=` replays on another executor.
* **audit()**: replay, then each mismatching step twice more from its exact recorded input state:
  `recorded` (the two replays agree with each other, not with the log: the recorded run computed
  the step wrong, or code or environment changed), `replay` (the replays disagree: the machine
  replaying is faulty now) or `transient`.
* **branch(name, at_step, trainer)**: a new branch from the exact state at `at_step`, run by another
  trainer of the same step program (another schedule or executor).
* **diff(a, b)**: first common step whose state differs, the program inputs that differ there (the
  learning rate input for an lr branch), the first program node whose result bits differ and the
  tensors that differ after. The first op comes from the reference interpreter run on both sides'
  exact inputs, not from the executor the run used.
* **Recording after a rewind** drops the old timeline past that step on this branch (log entries
  and snapshots); use `branch()` to keep both. Without a rewind, `step()` refuses to overwrite
  recorded steps: a reopened recording continues with `resume()` (replays to the last step, then
  appends).
* **Branches are immutable**: a branch copies the parent's log entries before its cut when it is
  made, so a later rewind and re-record of the parent never changes the branch's history; a branch
  name cannot be reused. The first recorded step always gets a snapshot, so a
  recorder attached mid run can replay every step it recorded.
* **At rest checks**: every snapshot must equal the state the log recorded after the step before
  it; a state that changed between a step and the next snapshot is reported at that step.

**Sampled challenges**: `truestar.trainreplay.challenge(tm, target_miss=..., bad_fraction=...)`
replays k steps drawn from the journal's chained hash and states the miss probability
C(N - b, k) / C(N, k) ([ATTEST.md](ATTEST.md#sampled-training-challenges)).

Honesty note: after a real change a branch diverges chaotically; the value is exact attribution of
the first divergence and exact replay of the unchanged prefix, not noise free final metrics.

Proof (tests): a run whose executor flips one mantissa bit (2^-32 relative) of one parameter at
step 9 finishes with finite, ordinary losses (fail before: nothing notices); replay names step 9
and the audit says `recorded`. Rewinds match the recorded state hashes bit for bit.
