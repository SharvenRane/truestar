"""Trust weighted challenge sampling (roadmap 04-06, truestar.attest.trust): per (device class, kernel,
shape) key a check rate that falls with clean replays and resets on a failure, an exact per step draw
from the journal head, nonce and an optional public beacon value, and a worst case miss probability.
Opt in: the uniform challenge is unchanged.

Fail before (e7d67f20): truestar.attest.trust does not exist."""

import hashlib
import itertools
import json
from fractions import Fraction

import pytest
import torch

from truestar.attest import challenge as C

F64 = torch.float64


def _head(i):
    return hashlib.sha256(f"head {i}".encode()).hexdigest()


def test_keys_and_buckets():
    from truestar.attest.trust import shape_bucket, trust_key
    assert shape_bucket((48, 1000)) == "64x1024"
    assert shape_bucket((1, 0, 2, 3)) == "1x1x2x4"
    assert shape_bucket(()) == "scalar" and shape_bucket("8x8") == "8x8"
    assert trust_key("cuda:sm_89", "b6db7a96", (48, 1000)) == "cuda:sm_89|b6db7a96|64x1024"
    with pytest.raises(C.ChallengeError) as e:
        trust_key("cuda|x", "k", (1,))
    assert e.value.code == "TS2127"


def test_rate_falls_with_clean_replays_and_resets_on_failure():
    from truestar.attest.trust import TrustLedger
    led = TrustLedger(floor="0.05", scale=10)
    k = "cpu:x86_64|prog|8x8"
    assert led.rate(k) == 1                                    # never checked: every step
    led = led.record([(k, True)] * 30)
    assert led.clean(k) == 30 and led.rate(k) == Fraction(10, 40)
    led = led.record([(k, True)] * 1000)
    assert led.rate(k) == Fraction(1, 20)                     # the floor, exactly 0.05
    failed = led.record([(k, False)])
    assert failed.rate(k) == 1 and failed.entries[k] == {"clean": 0, "failures": 1}
    assert led.clean(k) == 1030                               # record returns a new ledger
    back = TrustLedger.from_doc(json.loads(json.dumps(failed.to_doc())))
    assert back.to_doc() == failed.to_doc() and back.digest() == failed.digest() != led.digest()
    for bad in ({"floor": "0"}, {"floor": "1.5"}, {"scale": 0}, {"floor": "x"}):
        with pytest.raises(C.ChallengeError) as e:
            TrustLedger(**bad)
        assert e.value.code == "TS2127"


def test_draw_is_exact_deterministic_and_follows_the_rate():
    from truestar.attest.trust import TrustLedger, select_trust
    k_new, k_old = "gpu:a|p|8", "gpu:b|p|8"
    led = TrustLedger(floor="0.01", scale=4).record([(k_old, True)] * 36)   # rate 4/40 = 0.1
    keys = {s: (k_new if s < 10 else k_old) for s in range(60)}
    sel, rates = select_trust(_head(0), keys, led)
    assert all(s in sel for s in range(10))                   # rate 1 keys are always replayed
    assert rates[0] == 1 and rates[30] == Fraction(1, 10)
    assert select_trust(_head(0), keys, led) == (sel, rates)  # a function of its inputs
    # over many heads each step of the 0.1 key is drawn with frequency 0.1 (5 standard deviations)
    trials, hits = 2000, {s: 0 for s in range(10, 60)}
    for i in range(trials):
        for s in select_trust(_head(i), keys, led)[0]:
            if s >= 10:
                hits[s] += 1
    sd = (trials * 0.1 * 0.9) ** 0.5
    for s, h in hits.items():
        assert abs(h - trials * 0.1) < 5 * sd, (s, h)
    total = sum(hits.values())
    assert abs(total - trials * 50 * 0.1) < 5 * (trials * 50 * 0.09) ** 0.5


def test_beacon_and_nonce_change_the_draw():
    from truestar.attest.trust import TrustLedger, parse_beacon, select_trust
    led = TrustLedger(floor="0.5", scale=1).record([("a|b|1", True)] * 10)
    keys = {s: "a|b|1" for s in range(64)}
    base = select_trust(_head(1), keys, led)[0]
    beacon = "drand:4242:" + "ab" * 32
    with_beacon = select_trust(_head(1), keys, led, beacon=beacon)[0]
    assert with_beacon != base and select_trust(_head(1), keys, led, beacon=beacon)[0] == with_beacon
    assert select_trust(_head(1), keys, led, beacon="drand:4243:" + "ab" * 32)[0] != with_beacon
    assert select_trust(_head(1), keys, led, nonce=b"\x01")[0] != base
    assert parse_beacon(None) == b"" and len(parse_beacon("drand:1:" + "AB" * 16)) == 32
    assert parse_beacon("nist:7:" + "CD" * 64) == parse_beacon("nist:07:" + "cd" * 64)
    for bad in ("DRAND:1:" + "ab" * 32, "drand:1:abc", "drand::" + "ab" * 32, "beacon:1:" + "ab" * 32, "drand:1:" + "ab" * 8):
        with pytest.raises(C.ChallengeError) as e:
            select_trust(_head(1), keys, led, beacon=bad)
        assert e.value.code == "TS2127"


def test_miss_probability_is_the_worst_placement():
    """miss_trust equals the largest P(no bad step drawn) over every placement of b bad steps."""
    from truestar.attest.trust import miss_trust
    rates = [Fraction(1), Fraction(1, 2), Fraction(1, 4), Fraction(1, 10), Fraction(1, 10), Fraction(3, 5)]
    for b in range(len(rates) + 1):
        worst = Fraction(0) if b else Fraction(1)
        for bad in itertools.combinations(range(len(rates)), b):
            p = Fraction(1)
            for i in bad:
                p *= 1 - rates[i]
            worst = max(worst, p)
        assert miss_trust(rates, b) == worst, b
    # every step at one rate p: (1 - p)^b, the with replacement formula
    assert miss_trust([Fraction(1, 5)] * 50, 3) == Fraction(4, 5) ** 3


def test_report_recomputes_and_refuses_edits():
    from truestar.attest.trust import TrustLedger, select_trust, trust_report_doc
    led = TrustLedger(floor="0.2", scale=2).record([("x|p|4", True)] * 8)
    keys = {s: ("x|p|4" if s % 3 else "y|p|4") for s in range(30)}
    h = _head(5)
    sel, rates = select_trust(h, keys, led, b"\x09", "nist:12:" + "0f" * 64)
    results = [{"step": s, "ok": True, "detail": "replayed"} for s in sel]
    doc = trust_report_doc(h, keys, led, b"\x09", "nist:12:" + "0f" * 64, sel, results, 0.1)
    assert doc["schema"] == C.CHALLENGE_SCHEMA and doc["sampling"]["mode"] == "trust"
    assert C.check_report(doc) is None
    assert doc["sampling"]["rates"] == {"x|p|4": "1/5", "y|p|4": "1"}
    edited = json.loads(json.dumps(doc))
    edited["selected"] = [s for s in edited["selected"] if s % 3][:-1]
    assert "draw" in C.check_report(edited)
    edited = json.loads(json.dumps(doc))
    edited["sampling"]["ledger"]["entries"]["y|p|4"] = {"clean": 10 ** 6, "failures": 0}
    assert "ledger digest" in C.check_report(edited)
    edited = json.loads(json.dumps(doc))
    edited["miss_probability"] = 0.0
    assert "miss_probability" in C.check_report(edited)
    edited = json.loads(json.dumps(doc))
    edited["sampling"]["mode"] = "other"
    assert "not known" in C.check_report(edited)
    # the ledger after the challenge counts every replay of its key
    after = led.after(doc)
    replayed_x = sum(1 for s in sel if keys[s] == "x|p|4")
    assert after.clean("x|p|4") == 8 + replayed_x


def test_uniform_challenge_unchanged():
    """The opt in leaves the default draw and its report as they were."""
    h = _head(3)
    assert C.select(h, range(20), 5) == C.select(h, list(range(20)), 5)
    doc = C.report_doc(h, range(20), 5, False, b"", C.select(h, range(20), 5),
                       [{"step": s, "ok": True, "detail": ""} for s in C.select(h, range(20), 5)], 0.1)
    assert "sampling" not in doc and C.check_report(doc) is None


def test_trainreplay_trust_challenge_catches_a_new_key(tmp_path):
    """A recorded CPU run: steps on a key the verifier already trusts are replayed at the floor rate,
    steps on a new key (another shape bucket) are all replayed; the report verifies and the ledger
    counts the replays."""
    from test_challenge import _data, _trainer
    from truestar.attest.trust import TrustLedger, trust_key
    from truestar.trainreplay import TrainReplay, challenge, head
    tm = TrainReplay(_trainer(), str(tmp_path), snapshot_every=1)
    for b in _data(12):
        tm.step(*b)
    old, new = trust_key("cpu", "mlp", (8, 6)), trust_key("cpu", "mlp", (16, 6))
    led = TrustLedger(floor="0.25", scale=1).record([(old, True)] * 100)
    keys = {s: (new if s >= 9 else old) for s in range(12)}
    rep = challenge(tm, trust=led, step_keys=keys, beacon="drand:99:" + "5a" * 32, bad_fraction=0.1)
    d = rep.to_dict()
    assert rep.passed and {9, 10, 11} <= set(rep.selected)
    assert d["sampling"]["rates"] == {old: "1/4", new: "1"}
    assert C.check_report(d) is None
    assert rep.miss_probability == pytest.approx(0.5625)      # b = 2 of 12, both on the 1/4 key: (3/4)^2
    assert led.after(d).clean(new) == 3
    with pytest.raises(C.ChallengeError) as e:
        challenge(tm, trust=led)                               # no keys
    assert e.value.code == "TS2127"
    with pytest.raises(C.ChallengeError):
        challenge(tm, k=2, beacon="drand:1:" + "00" * 32)      # a beacon only with trust sampling
    # the command line draws the same steps for one key
    from truestar.cli import main
    lf = tmp_path / "ledger.json"
    lf.write_text(json.dumps(led.to_doc()))
    import io
    import contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert main(["attest", "select", str(tmp_path), "--trust", str(lf), "--key", old,
                     "--beacon", "drand:99:" + "5a" * 32, "--format", "agent"]) == 0
    out = json.loads(buf.getvalue())
    from truestar.attest.trust import select_trust
    assert out["selected"] == select_trust(head(tm), {s: old for s in range(12)}, led, b"", "drand:99:" + "5a" * 32)[0]
    assert out["rate"] == "1/4"
