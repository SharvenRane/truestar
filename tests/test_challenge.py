"""Sampled training challenges (docs/ATTEST.md): the miss probability math against brute force,
deterministic selection from the journal's own hash, and CPU replay of the selected steps of a
recorded run with one tampered step.

Fail before (c2971d7e): truestar.attest and truestar.trainreplay.challenge do not exist."""

import copy
import hashlib
import itertools
import json
import os
from fractions import Fraction

import pytest
import torch
from torch import nn
from torch.export import Dim

from truestar import ir
from truestar import train as T
from truestar.attest import challenge as C
from truestar.frontend.function import ReferenceExecutor
from truestar.trainreplay import TrainReplay, challenge, head

F64 = torch.float64


# ----------------------------------------------------------------------------- math


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6])
def test_miss_without_replacement_matches_enumeration(n):
    """C(n - b, k) / C(n, k) equals the share of k subsets with no bad step, every b and k."""
    for b in range(n + 1):
        bad = set(range(b))
        for k in range(n + 1):
            subsets = list(itertools.combinations(range(n), k))
            misses = sum(1 for s in subsets if not bad & set(s))
            assert C.miss_exact(n, b, k) == Fraction(misses, len(subsets)), (n, b, k)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
def test_miss_with_replacement_matches_enumeration(n):
    """(1 - b / n)^k equals the share of ordered k draws (with repeats) that avoid every bad step."""
    for b in range(n + 1):
        for k in range(4):
            draws = list(itertools.product(range(n), repeat=k))
            misses = sum(1 for d in draws if all(x >= b for x in d))
            assert C.miss_with_replacement(b / n, k) == pytest.approx(misses / len(draws), abs=1e-15)


def test_without_replacement_never_misses_more():
    for n in range(1, 30):
        for b in range(1, n + 1):
            for k in range(n + 1):
                assert C.miss_without_replacement(n, b, k) <= C.miss_with_replacement(b / n, k) + 1e-15


def test_steps_needed_is_the_smallest_k():
    for n in (5, 20, 64, 200):
        for b in (1, 2, 5):
            if b > n:
                continue
            for target in (0.5, 0.1, 0.01, 1e-3):
                k = C.steps_needed(target, n=n, bad=b)
                assert C.miss_exact(n, b, k) <= Fraction(target)
                assert k == 0 or C.miss_exact(n, b, k - 1) > Fraction(target)
    for s in (0.01, 0.05, 0.1, 0.3, 0.5):
        for target in (0.5, 0.05, 1e-6):
            k = C.steps_needed(target, fraction=s, replacement=True)
            assert (1 - s) ** k <= target < (1 - s) ** (k - 1)
    # the plan's numbers: k = 20 distinct steps of 100 with 10% bad miss with 0.095; (0.9)^20 = 0.12
    assert C.miss_without_replacement(100, 10, 20) == pytest.approx(0.0951, abs=1e-4)
    assert C.miss_with_replacement(0.1, 20) == pytest.approx(0.1216, abs=1e-4)
    assert C.bad_steps(0.1, 30) == 3 and C.bad_steps(0.001, 30) == 1


def test_bad_requests_are_refused_by_code():
    with pytest.raises(C.ChallengeError) as e:
        C.steps_needed(0.0, n=10, bad=1)
    assert e.value.code == "TS2127"
    with pytest.raises(C.ChallengeError):
        C.select("00" * 32, [0, 1, 2], 4)
    with pytest.raises(C.ChallengeError):
        C.select("zz", [0, 1, 2], 1)
    with pytest.raises(C.ChallengeError):
        C.miss_with_replacement(1.5, 2)


# ----------------------------------------------------------------------------- selection


def test_selection_is_deterministic_and_depends_on_every_entry():
    entries = [{"step": i, "loss": float(i).hex(), "state": hashlib.sha256(b"%d" % i).hexdigest()} for i in range(50)]
    h = C.journal_head(entries)
    assert h == C.journal_head(list(reversed(entries)))       # step order, not file order
    a = C.select(h, range(50), 10)
    assert a == C.select(h, range(50), 10) and len(set(a)) == 10
    assert C.select(h, range(50), 10, nonce=b"\x01") != a      # a verifier nonce changes the draw
    assert C.select(h, range(50), 10, replacement=True) == C.select(h, range(50), 10, replacement=True)
    for i in (0, 25, 49):                                       # any entry edited: another head
        e2 = copy.deepcopy(entries)
        e2[i]["loss"] = float(i + 1).hex()
        assert C.journal_head(e2) != h
    # fixed vector: the head and draw of this journal never change (a release that changed them
    # would change every committed challenge)
    assert C.journal_head([{"step": 0}]) == hashlib.sha256(
        hashlib.sha256(b"truestar.trainjournal/1\x00").digest() + b'{"step":0}').hexdigest()


def test_selection_frequencies_match_the_stated_probability():
    """Over 4000 heads, a fixed bad step is drawn with frequency k / n (1 minus the stated miss)."""
    n, k, trials = 20, 5, 4000
    hits = [0] * n
    misses_pair = 0
    for t in range(trials):
        h = hashlib.sha256(b"head %d" % t).hexdigest()
        sel = set(C.select(h, range(n), k))
        for s in sel:
            hits[s] += 1
        misses_pair += not ({3, 11} & sel)
    for s in range(n):
        p = k / n
        sd = (trials * p * (1 - p)) ** 0.5
        assert abs(hits[s] - trials * p) < 5 * sd, (s, hits[s])
    want = C.miss_without_replacement(n, 2, k)                  # two bad steps
    sd = (trials * want * (1 - want)) ** 0.5
    assert abs(misses_pair - trials * want) < 5 * sd


# ----------------------------------------------------------------------------- replay


class _MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(6, 16), nn.Tanh(), nn.Linear(16, 3))

    def forward(self, x):
        return self.body(x)


_PROG = {}


def _trainer(executor=None):
    if "p" not in _PROG:
        torch.manual_seed(0)
        m = _MLP().double().eval()
        _PROG["p"] = (m, ir.import_module(copy.deepcopy(m), (torch.randn(2, 6, dtype=F64),),
                                          dynamic_shapes=({0: Dim("B", min=1, max=64)},)))
    m, prog = _PROG["p"]
    return T.Trainer(T.build_train_step(prog, T.MSE(), T.AdamW(1e-2), m), lr=1e-2, executor=executor)


def _data(n):
    g = torch.Generator().manual_seed(7)
    return [(torch.randn(8, 6, generator=g, dtype=F64), torch.randn(8, 3, generator=g, dtype=F64)) for _ in range(n)]


class _Tamper:
    """An executor that flips one low mantissa bit of a parameter output on its ``at``-th call: the
    recorded run computes that one step wrong and every later step honestly from the wrong state."""

    def __init__(self, at):
        self.at, self.calls, self.inner = at, 0, ReferenceExecutor()

    def prepare(self, program):
        run = self.inner.prepare(program)

        def go(inputs):
            outs = list(run(inputs))
            if self.calls == self.at:
                t = outs[3].clone()
                t.reshape(-1).view(torch.int64)[0] ^= 1 << 20
                outs[3] = t
            self.calls += 1
            return outs
        return go


N_STEPS, BAD = 16, 6


@pytest.fixture(scope="module")
def tampered(tmp_path_factory):
    """A 16 step run recorded with step 6 computed wrong, snapshot every step (each step is checked
    alone, so exactly one of the 16 is bad)."""
    root = str(tmp_path_factory.mktemp("tampered"))
    tm = TrainReplay(_trainer(executor=_Tamper(BAD)), root, snapshot_every=1)
    for b in _data(N_STEPS):
        tm.step(*b)
    tm.trainer._run = ReferenceExecutor().prepare(tm.trainer.step_def.program)   # the verifier's healthy machine
    return tm


def test_challenge_catches_the_tampered_step_when_drawn(tampered):
    tm = tampered
    h = head(tm)
    k = C.steps_needed(0.3, n=N_STEPS, bad=1)                   # miss (16 - k) / 16 <= 0.3
    assert k == 12
    # the draw from the record's own hash: replay passes exactly when step 6 is not drawn
    rep = challenge(tm, k=k, bad_fraction=1 / N_STEPS, committed_head=h)
    assert rep.selected == C.select(h, range(N_STEPS), k)
    assert rep.miss_probability == pytest.approx(4 / 16)
    assert rep.passed == (BAD not in rep.selected)
    if not rep.passed:
        assert rep.failed_steps == [BAD]
    # verifier nonces: one draw that includes the bad step (caught, named) and one that misses it
    # (passes, with the stated chance of that); the nonces are searched on the selection alone
    hit = next(bytes([i]) for i in range(256) if BAD in C.select(h, range(N_STEPS), k, nonce=bytes([i])))
    miss = next(bytes([i]) for i in range(256) if BAD not in C.select(h, range(N_STEPS), k, nonce=bytes([i])))
    caught = challenge(tm, k=k, bad_fraction=1 / N_STEPS, nonce=hit)
    assert not caught.passed and caught.failed_steps == [BAD]
    bad_row = next(r for r in caught.to_dict()["results"] if r["step"] == BAD)
    assert bad_row["code"] == "TS2126" and not bad_row["ok"]
    missed = challenge(tm, k=k, bad_fraction=1 / N_STEPS, nonce=miss)
    assert missed.passed and BAD not in missed.selected
    assert C.check_report(caught.to_dict()) is None and C.check_report(missed.to_dict()) is None
    # every step drawn: caught for certain, stated miss 0
    full = challenge(tm, k=N_STEPS, bad_fraction=1 / N_STEPS)
    assert full.failed_steps == [BAD] and full.miss_probability == 0.0


def test_honest_run_passes_and_a_changed_journal_is_refused(tmp_path):
    tm = TrainReplay(_trainer(), str(tmp_path), snapshot_every=4)
    for b in _data(10):
        tm.step(*b)
    h = head(tm)
    rep = challenge(tm, target_miss=0.2, bad_fraction=0.3)
    assert rep.passed and len(rep.selected) == C.steps_needed(0.2, n=10, fraction=0.3)
    assert "PASSED" in rep.text()
    state_before = tm.trainer.checkpoint_bytes()
    challenge(tm, k=3)
    assert tm.trainer.checkpoint_bytes() == state_before        # the trainer is left as it was
    # a report edited to drop a hard step no longer matches its own head
    d = rep.to_dict()
    d["selected"] = d["selected"][:-1] + [next(s for s in range(10) if s not in d["selected"])]
    assert "draws" in C.check_report(d)
    d = rep.to_dict()
    d["miss_probability"] = 0.0
    assert "miss_probability" in C.check_report(d)
    # the record changes after the commitment: refused before replay
    tm.log[3] = dict(tm.log[3], loss=float(1.0).hex())
    with pytest.raises(C.ChallengeError) as e:
        challenge(tm, k=3, committed_head=h)
    assert e.value.code == "TS2129"


def test_select_command_reads_the_journal(tmp_path, capsys):
    from truestar.cli import main
    tm = TrainReplay(_trainer(), str(tmp_path), snapshot_every=5)
    for b in _data(8):
        tm.step(*b)
    assert main(["attest", "select", str(tmp_path), "--k", "3", "--format", "agent"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["journal_head"] == head(tm) and doc["selected"] == C.select(head(tm), range(8), 3)
    assert doc["miss_probability"] == pytest.approx(C.miss_without_replacement(8, 1, 3))
    assert main(["attest", "select", str(tmp_path), "--k", "9", "--format", "agent"]) == 2
    assert json.loads(capsys.readouterr().out)["issues"][0]["code"] == "TS2127"
    assert os.path.exists(os.path.join(str(tmp_path), "branches", "main", "log.jsonl"))
