"""Training replay (docs/TRAIN_REPLAY.md): exact rewind, branch and diff, and silent data
corruption found by replay."""

import copy

import pytest
import torch
from torch import nn
from torch.export import Dim

from truestar import ir
from truestar import train as T
from truestar.frontend.function import ReferenceExecutor
from truestar.trainreplay import ReplayMismatch, TrainReplay, diff, state_sha

F64 = torch.float64


class _MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(6, 16), nn.Tanh(), nn.Linear(16, 3))

    def forward(self, x):
        return self.body(x)


_PROG = {}


def _trainer(lr=1e-2, executor=None):
    if "p" not in _PROG:
        torch.manual_seed(0)
        m = _MLP().double().eval()
        _PROG["p"] = (m, ir.import_module(copy.deepcopy(m), (torch.randn(2, 6, dtype=F64),),
                                          dynamic_shapes=({0: Dim("B", min=1, max=64)},)))
    m, prog = _PROG["p"]
    return T.Trainer(T.build_train_step(prog, T.MSE(), T.AdamW(1e-2), m), lr=lr, executor=executor)


def _data(n=25):
    g = torch.Generator().manual_seed(7)
    return [(torch.randn(8, 6, generator=g, dtype=F64), torch.randn(8, 3, generator=g, dtype=F64)) for _ in range(n)]


class _Faulty:
    """An executor that silently flips one low mantissa bit of the first output tensor the program
    returns for the parameters on its ``at``-th call: a silent data corruption, no NaN, no error."""

    def __init__(self, at):
        self.at, self.calls, self.inner = at, 0, ReferenceExecutor()

    def prepare(self, program):
        run = self.inner.prepare(program)

        def go(inputs):
            outs = list(run(inputs))
            if self.calls == self.at:
                t = outs[3].clone()
                flat = t.reshape(-1).view(torch.int64)
                flat[0] ^= 1 << 20
                outs[3] = t
            self.calls += 1
            return outs
        return go


def test_rewind_is_bit_exact(tmp_path):
    tm = TrainReplay(_trainer(), str(tmp_path), snapshot_every=5)
    states = {}
    for k, b in enumerate(_data(23)):
        states[k] = state_sha(tm.trainer)
        tm.step(*b)
    for k in (0, 7, 13, 22):
        tm.rewind(k)
        assert tm.trainer.step_count == k
        assert state_sha(tm.trainer) == states[k]
    # continuing after a rewind gives the recorded steps again
    tm.rewind(11)
    for k in range(11, 15):
        tm.trainer.train_step(*tm._batch(k))
        assert state_sha(tm.trainer) == tm.log[k]["state"]


def test_snapshots_are_delta_compressed(tmp_path):
    tm = TrainReplay(_trainer(), str(tmp_path), snapshot_every=2, full_every=8)
    for b in _data(18):
        tm.step(*b)
    # step 0 is the initial state (zero optimizer moments); compare with a later whole snapshot
    fulls = [s["stored_bytes"] for k, s in tm.snaps.items() if s["base"] is None and k > 0]
    deltas = [s["stored_bytes"] for s in tm.snaps.values() if s["base"] is not None]
    raw = sum(t.numel() * t.element_size() for t in tm.trainer.state.values())
    assert fulls and deltas
    assert max(deltas) < raw
    # float64 Adam state: low mantissa bits are noise, so a delta saves only the sign and exponent
    # planes (measured 3% on this run); it must never cost more than a whole snapshot
    assert sum(deltas) / len(deltas) <= fulls[0]
    for k in tm.snaps:
        tm._restore(k)  # the stored form round trips exactly (restore checks the state hash)


def test_silent_corruption_is_named_by_replay(tmp_path):
    """Fail before: the run with a flipped bit at step 9 raises nothing, its loss stays finite and
    ordinary. Pass after: replay names step 9, and the audit says the recorded run is at fault."""
    tm = TrainReplay(_trainer(executor=_Faulty(9)), str(tmp_path), snapshot_every=5)
    losses = [tm.step(*b).loss for b in _data(20)]
    assert all(torch.isfinite(torch.tensor(losses)))
    clean = _trainer()
    for b in _data(20):
        clean.train_step(*b)
    assert state_sha(clean) != state_sha(tm.trainer)  # the corruption changed the run
    tm.trainer._run = ReferenceExecutor().prepare(tm.trainer.step_def.program)  # replay on a healthy machine
    rep = tm.replay()
    assert [s for s, _ in rep.mismatches] == [9]
    aud = tm.audit()
    assert [(f["step"], f["verdict"]) for f in aud.findings] == [(9, "recorded")]
    # the machine reproduces the recorded run, fault included: a rewind past it restores the
    # recorded (corrupted) state from the snapshot after the fault
    tm.rewind(12)
    assert state_sha(tm.trainer) == tm.log[11]["state"]
    # a rewind whose replay has to cross the faulty step stops there
    tm.snaps.pop(10)
    with pytest.raises(ReplayMismatch) as e:
        tm.rewind(12)
    assert e.value.step == 9


def test_faulty_replay_machine_is_blamed(tmp_path):
    tm = TrainReplay(_trainer(), str(tmp_path), snapshot_every=5)
    for b in _data(12):
        tm.step(*b)
    rep = tm.replay(executor=_Faulty(3))
    assert [s for s, _ in rep.mismatches] == [3]
    assert tm.replay().ok
    aud = tm.audit(executor=_Faulty(3))
    assert aud.findings and aud.findings[0]["step"] == 3
    assert aud.findings[0]["verdict"] in ("transient", "replay")


def test_branch_diff_names_first_step_and_op(tmp_path):
    tm = TrainReplay(_trainer(lr=1e-2), str(tmp_path), snapshot_every=5)
    data = _data(16)
    for b in data:
        tm.step(*b)
    same = tm.branch("same", 8, trainer=_trainer(lr=1e-2))
    for b in tm.batches(8, 16):
        same.step(*b)
    assert diff(tm, same).step is None
    half = tm.branch("lr_half", 8, trainer=_trainer(lr=5e-3))
    for b in tm.batches(8, 16):
        half.step(*b)
    d = diff(tm, half)
    assert d.step == 8 and d.common_steps == 16
    assert d.inputs == [tm.trainer.step_def.program.inputs[len(tm.trainer.step_def.batch_inputs)].name]
    assert d.first_op is not None
    assert d.tensors and all(x > 0 for _, x in d.tensors)
    assert "first divergent step 8" in d.text()


def test_reopen_from_disk(tmp_path):
    tm = TrainReplay(_trainer(), str(tmp_path), snapshot_every=4)
    for b in _data(9):
        tm.step(*b)
    again = TrainReplay(_trainer(), str(tmp_path), snapshot_every=4)
    assert again.steps == list(range(9))
    again.rewind(6)
    assert state_sha(again.trainer) == tm.log[5]["state"]


# ---------------------------------------------------------------- review fixes


def test_change_at_rest_before_a_snapshot_is_found(tmp_path):
    """H1: one bit flipped in a carried tensor after step 9, before the snapshot at 10. Before:
    replay ok and audit ok."""
    tm = TrainReplay(_trainer(), str(tmp_path), snapshot_every=5)
    data = _data(15)
    for k, b in enumerate(data):
        if k == 10:
            n = tm.trainer.step_def.carried[0]
            t = tm.trainer.state[n].clone()
            t.reshape(-1).view(torch.int64)[0] ^= 1 << 20
            tm.trainer.state[n] = t
        tm.step(*b)
    rep = tm.replay()
    assert [s for s, _ in rep.mismatches] == [9] and "at rest" in rep.mismatches[0][1]
    aud = tm.audit()
    assert [(f["step"], f["verdict"]) for f in aud.findings] == [(9, "at_rest")]
    with pytest.raises(ReplayMismatch):
        tm.rewind(12)


def test_recording_after_rewind_is_one_timeline(tmp_path):
    """H2: rewind to 4, then record 4..14 with new batches. Before: replay mismatches at 5 and 10
    and the audit blamed a healthy run."""
    tm = TrainReplay(_trainer(), str(tmp_path), snapshot_every=5)
    for b in _data(15):
        tm.step(*b)
    tm.rewind(4)
    g = torch.Generator().manual_seed(99)
    for _ in range(4, 15):
        tm.step(torch.randn(8, 6, generator=g, dtype=F64), torch.randn(8, 3, generator=g, dtype=F64))
    rep = tm.replay()
    assert rep.ok and rep.checked == 15, rep.text()
    assert tm.audit().ok
    tm.rewind(12)
    assert state_sha(tm.trainer) == tm.log[11]["state"]
    again = TrainReplay(_trainer(), str(tmp_path), snapshot_every=5)
    assert again.steps == list(range(15))


def test_attach_mid_run_replays_every_recorded_step(tmp_path):
    """M3: before, attaching at step 3 with snapshot_every 5 left steps 3 and 4 unreplayed while the
    report said every step reproduced."""
    tr = _trainer()
    data = _data(9)
    for b in data[:3]:
        tr.train_step(*b)
    tm = TrainReplay(tr, str(tmp_path), snapshot_every=5)
    for b in data[3:]:
        tm.step(*b)
    rep = tm.replay()
    assert rep.ok and rep.checked == rep.recorded == 6
    tm.rewind(3)


class _AlwaysFaulty(_Faulty):
    """Fires on every call with different bits: a replaying machine that is broken now."""

    def prepare(self, program):
        run = self.inner.prepare(program)

        def go(inputs):
            outs = list(run(inputs))
            t = outs[3].clone()
            t.reshape(-1).view(torch.int64)[0] ^= 1 << (10 + self.calls % 30)
            outs[3] = t
            self.calls += 1
            return outs
        return go


def test_replay_machine_verdict(tmp_path):
    """M5: the "replay" verdict branch is exercised."""
    tm = TrainReplay(_trainer(), str(tmp_path), snapshot_every=5)
    for b in _data(6):
        tm.step(*b)
    aud = tm.audit(executor=_AlwaysFaulty(0))
    assert aud.findings and aud.findings[0]["verdict"] == "replay"


# ---------------------------------------------------------------- review fixes


def test_branch_history_is_immutable(tmp_path):
    """a review finding (probe tr_probe2): before, a branch read its pre cut steps from the parent's live log,
    so rewinding main to 3 and recording new data rewrote the branch's history silently."""
    tm = TrainReplay(_trainer(), str(tmp_path), snapshot_every=5)
    for b in _data(16):
        tm.step(*b)
    br = tm.branch("b10", 10, trainer=_trainer())
    for b in tm.batches(10, 16):
        br.step(*b)
    before5 = dict(br._entry(5))
    tm.rewind(3)
    g = torch.Generator().manual_seed(42)
    for _ in range(3, 16):
        tm.step(torch.randn(8, 6, generator=g, dtype=F64), torch.randn(8, 3, generator=g, dtype=F64))
    assert br._entry(5) == before5 != tm._entry(5)
    again = TrainReplay(_trainer(), str(tmp_path), "b10")
    assert again._entry(5) == before5
    d = diff(tm, br)
    assert d.step == 3  # the re-recorded main diverges from the branch's copy at step 3
    assert br.replay().ok
    with pytest.raises(ValueError, match="immutable"):
        tm.branch("b10", 4, trainer=_trainer())


def test_reopen_and_step_never_wipes(tmp_path):
    """before, reopening with a fresh trainer and calling step() at step 0 rewrote log.jsonl
    to one line. Now step() refuses; resume() appends."""
    tm = TrainReplay(_trainer(), str(tmp_path), snapshot_every=4)
    data = _data(12)
    for b in data[:9]:
        tm.step(*b)
    again = TrainReplay(_trainer(), str(tmp_path), snapshot_every=4)
    with pytest.raises(ValueError, match="resume"):
        again.step(*data[9])
    lines = open(tmp_path / "branches" / "main" / "log.jsonl").read().splitlines()
    assert len(lines) == 9
    again.resume()
    for b in data[9:]:
        again.step(*b)
    assert again.steps == list(range(12))
    assert again.replay().ok


def test_audit_classifies_compute_fault_after_an_at_rest_finding(tmp_path):
    """classify used the checked restore, so an at rest finding at its base snapshot turned a
    later compute fault into "replay"."""
    tm = TrainReplay(_trainer(executor=_Faulty(12)), str(tmp_path), snapshot_every=5)
    for k, b in enumerate(_data(15)):
        if k == 10:
            n = tm.trainer.step_def.carried[0]
            t = tm.trainer.state[n].clone()
            t.reshape(-1).view(torch.int64)[0] ^= 1 << 20
            tm.trainer.state[n] = t
        tm.step(*b)
    tm.trainer._run = ReferenceExecutor().prepare(tm.trainer.step_def.program)
    aud = tm.audit()
    v = {f["step"]: f["verdict"] for f in aud.findings}
    assert v.get(9) == "at_rest" and v.get(12) == "recorded", aud.text()



def test_torn_last_line_is_dropped_with_a_warning(tmp_path):
    """before, a crash mid append left a torn last line and reopening raised
    JSONDecodeError, so resume() was impossible."""
    tm = TrainReplay(_trainer(), str(tmp_path), snapshot_every=4)
    data = _data(8)
    for b in data[:6]:
        tm.step(*b)
    p = tmp_path / "branches" / "main" / "log.jsonl"
    p.write_text(p.read_text() + '{"step": 6, "batch": "ab')  # the torn append of step 6
    with pytest.warns(RuntimeWarning, match="torn"):
        again = TrainReplay(_trainer(), str(tmp_path), snapshot_every=4)
    assert again.steps == list(range(6))
    again.resume()
    for b in data[6:]:
        again.step(*b)
    assert again.steps == list(range(8)) and again.replay().ok
    lines = p.read_text().splitlines()
    lines.insert(2, "garbage")
    p.write_text("\n".join(lines) + "\n")
    with pytest.raises(ReplayMismatch, match="corrupt at line 3"):
        TrainReplay(_trainer(), str(tmp_path))


def test_branch_without_trainer(tmp_path):
    """before, branch() without trainer= failed (deepcopy of sys.stdout)."""
    tm = TrainReplay(_trainer(), str(tmp_path), snapshot_every=4)
    for b in _data(8):
        tm.step(*b)
    b = tm.branch("copy", 5)
    assert b.trainer is not tm.trainer and b.trainer.stream is tm.trainer.stream
    for x in tm.batches(5, 8):
        b.step(*x)
    assert diff(tm, b).step is None
