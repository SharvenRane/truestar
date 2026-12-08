"""Trust weighted challenge sampling: check new (device class, kernel, shape) keys often, proven ones rarely.

The plain challenge (:mod:`truestar.attest.challenge`) draws k steps uniformly. A verifier who has
already replayed many steps of one device class, program and shape cleanly can spend fewer replays
there and more on keys it has never seen. This module is that policy, opt in only:

* a :class:`TrustLedger` (the verifier's, never the prover's) keeps, per key, the count N of clean
  replays since the last failure. The check rate of a key is ``p(N) = max(floor, scale / (scale + N))``:
  1 for a key never checked, falling as clean replays accumulate, never below ``floor``. A failed
  replay resets N to 0, so the key is checked at rate 1 again.
* :func:`select_trust` decides every recorded step on its own: step s is replayed when
  ``u(s) < p(key(s))``, with ``u(s)`` a uniform number in [0, 1) from sha256 of the journal head, the
  verifier's nonce, the optional public beacon value and s. The comparison is exact (integers), so
  anyone holding the report recomputes the same selection.
* the stated miss probability is the worst case over where b bad steps sit: the product of the b
  largest ``1 - p(s)`` (:func:`miss_trust`), so a prover who knows the rates and puts the bad steps on
  the least checked key is covered.
* outsider mode: a public beacon value published after the journal head was committed
  (``drand:ROUND:HEX`` or ``nist:PULSE:HEX``, the value fetched by whoever runs the challenge) is mixed
  into every draw and recorded, so the operator cannot pick the draw. Nothing here fetches it.

    from truestar.attest.trust import TrustLedger, select_trust, trust_key
    ledger = TrustLedger(floor="0.02", scale=50)
    key = trust_key("cuda:sm_89", "b6db7a96", (64, 1024))     # device class, program or kernel, shape
    sel, rates = select_trust(head, {s: key for s in steps}, ledger, beacon="drand:1234:ab...")
    ledger = ledger.after(report)                               # count the replays of a finished challenge

Assumptions: steps fail independently of the draw, and a key's past clean replays say something
about its later steps; neither holds against a prover who fails only after many clean steps on a
key, which ``floor`` bounds (every step keeps at least that rate). Consistency, not accuracy: a
replay on the same kind of device catches a step that does not recompute, not a kernel that is
wrong the same way every time.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .challenge import CHALLENGE_SCHEMA, ChallengeError, _head_bytes, bad_steps, ranges

LEDGER_SCHEMA = "truestar.trustledger/1"
_DRAW_DOMAIN = b"truestar.trustsample/1 draw\x00"
_BEACON_DOMAIN = b"truestar.trustsample/1 beacon\x00"
_BEACON = re.compile(r"^(drand|nist):([0-9]+):([0-9a-fA-F]{32,256})$")
_KEY_SEP = "|"


def _decimal(value: Any, what: str) -> Fraction:
    try:
        f = Fraction(str(value))
    except (TypeError, ValueError, ZeroDivisionError):
        raise ChallengeError("TS2127", f"{what} must be a number, got {value!r}") from None
    return f


def shape_bucket(shape: Any) -> str:
    """A shape's bucket: every dimension rounded up to a power of two, joined with ``x``.

    Args:
        shape: a sequence of ints (or a string, returned unchanged).

    Returns:
        For example ``"64x1024"`` for ``(48, 1000)``; ``"scalar"`` for ``()``.

    Example:
        from truestar.attest.trust import shape_bucket
        assert shape_bucket((48, 1000)) == "64x1024"
    """
    if isinstance(shape, str):
        return shape
    dims = []
    for d in shape:
        d = int(d)
        if d < 0:
            raise ChallengeError("TS2127", f"a shape dimension is negative: {d}")
        dims.append(1 if d <= 1 else 1 << (d - 1).bit_length())
    return "x".join(str(d) for d in dims) or "scalar"


def trust_key(device_class: str, kernel: str, shape: Any) -> str:
    """The ledger key of a (device class, kernel or program, shape bucket) triple.

    Args:
        device_class: for example ``"cuda:sm_89"`` or ``"cpu:x86_64"`` (the caller's naming, kept as is).
        kernel: a kernel name, or a program hash for a whole training step.
        shape: the shape (bucketed by :func:`shape_bucket`) or a bucket string.

    Returns:
        ``"device|kernel|bucket"``.
    """
    parts = [str(device_class), str(kernel), shape_bucket(shape)]
    if any(not p or _KEY_SEP in p for p in parts):
        raise ChallengeError("TS2127", f"a trust key part is empty or holds {_KEY_SEP!r}: {parts}")
    return _KEY_SEP.join(parts)


def parse_beacon(spec: Optional[str]) -> bytes:
    """The bytes a public beacon value mixes into the draw (empty for none).

    Args:
        spec: ``"drand:ROUND:HEX"`` or ``"nist:PULSE:HEX"`` (the published randomness, 16 to 128 bytes
            as hex), or None.

    Returns:
        32 bytes, or ``b""`` for None.
    """
    if spec is None or spec == "":
        return b""
    m = _BEACON.match(spec)
    if not m or len(m.group(3)) % 2:
        raise ChallengeError("TS2127", f"a beacon is drand:ROUND:HEX or nist:PULSE:HEX (16 to 128 bytes of hex), "
                                       f"got {spec!r}")
    canon = f"{m.group(1)}:{int(m.group(2))}:{m.group(3).lower()}"
    return hashlib.sha256(_BEACON_DOMAIN + canon.encode("ascii")).digest()


@dataclass
class TrustLedger:
    """Per key clean replay counts and the rate rule ``p(N) = max(floor, scale / (scale + N))``.

    Args:
        floor: the smallest rate, a decimal string or number in (0, 1] (kept exact).
        scale: N at which the rate has halved from 1, at least 1.
        entries: ``{key: {"clean": N, "failures": F}}``.
    """

    floor: str = "0.01"
    scale: int = 100
    entries: Dict[str, Dict[str, int]] = field(default_factory=dict)

    def __post_init__(self):
        f = _decimal(self.floor, "the floor")
        if not 0 < f <= 1:
            raise ChallengeError("TS2127", f"the floor must be in (0, 1], got {self.floor!r}")
        if int(self.scale) < 1:
            raise ChallengeError("TS2127", f"the scale must be at least 1, got {self.scale!r}")
        self.floor, self.scale = str(self.floor), int(self.scale)
        for k, e in self.entries.items():
            if int(e.get("clean", 0)) < 0 or int(e.get("failures", 0)) < 0:
                raise ChallengeError("TS2127", f"the ledger entry of {k!r} has a negative count")

    def clean(self, key: str) -> int:
        """N: clean replays of ``key`` since its last failure.

        Args:
            key: a :func:`trust_key`.

        Returns:
            The count (0 for an unknown key).
        """
        return int(self.entries.get(key, {}).get("clean", 0))

    def rate(self, key: str) -> Fraction:
        """The exact check rate of ``key``.

        Args:
            key: a :func:`trust_key`.

        Returns:
            ``max(floor, scale / (scale + N))``.

        Example:
            from truestar.attest.trust import TrustLedger
            led = TrustLedger(floor="0.1", scale=10, entries={"a|b|1": {"clean": 30, "failures": 0}})
            assert led.rate("new|key|1") == 1 and led.rate("a|b|1") == 0.25
        """
        return max(Fraction(self.floor), Fraction(self.scale, self.scale + self.clean(key)))

    def record(self, outcomes: Iterable[Tuple[str, bool]]) -> "TrustLedger":
        """A new ledger after replays: each clean one adds 1 to its key, a failure resets it to 0.

        Args:
            outcomes: (key, replayed to its recorded bits) pairs, in order.

        Returns:
            The updated ledger (this one is left as it was).
        """
        e = {k: dict(v) for k, v in self.entries.items()}
        for key, ok in outcomes:
            row = e.setdefault(key, {"clean": 0, "failures": 0})
            if ok:
                row["clean"] = int(row.get("clean", 0)) + 1
            else:
                row["clean"], row["failures"] = 0, int(row.get("failures", 0)) + 1
        return TrustLedger(self.floor, self.scale, dict(sorted(e.items())))

    def after(self, report: Mapping[str, Any]) -> "TrustLedger":
        """The ledger after a finished trust weighted challenge (its replays counted per key).

        Args:
            report: a challenge report made with this ledger (:func:`trust_report_doc`).

        Returns:
            The updated ledger.
        """
        keys = _keys_of(report["sampling"]["keys"])
        return self.record((keys[r["step"]], bool(r["ok"])) for r in sorted(report["results"], key=lambda r: r["step"]))

    def to_doc(self) -> Dict[str, Any]:
        """The ledger as a JSON ready document (schema ``truestar.trustledger/1``)."""
        return {"schema": LEDGER_SCHEMA, "floor": self.floor, "scale": self.scale,
                "entries": {k: {"clean": int(v.get("clean", 0)), "failures": int(v.get("failures", 0))}
                            for k, v in sorted(self.entries.items())}}

    @classmethod
    def from_doc(cls, doc: Mapping[str, Any]) -> "TrustLedger":
        """Read a ledger document.

        Args:
            doc: a :meth:`to_doc` document.

        Returns:
            The ledger.
        """
        if doc.get("schema") != LEDGER_SCHEMA:
            raise ChallengeError("TS2127", f"not a trust ledger (schema {doc.get('schema')!r})")
        return cls(doc["floor"], int(doc["scale"]), {k: dict(v) for k, v in doc.get("entries", {}).items()})

    def digest(self) -> str:
        """sha256 of the canonical ledger document."""
        return hashlib.sha256(json.dumps(self.to_doc(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _draw(head: bytes, nonce: bytes, beacon: bytes, step: int) -> int:
    return int.from_bytes(hashlib.sha256(_DRAW_DOMAIN + head + nonce + beacon + int(step).to_bytes(8, "big",
                                                                                                    signed=True)).digest(), "big")


def select_trust(head: str, step_keys: Mapping[int, str], ledger: TrustLedger, nonce: bytes = b"",
                 beacon: Optional[str] = None) -> Tuple[List[int], Dict[int, Fraction]]:
    """The steps a trust weighted challenge replays, each decided on its own at its key's rate.

    Args:
        head: the journal head (:func:`truestar.attest.challenge.journal_head`).
        step_keys: ``{step: trust key}`` for every recorded step.
        ledger: the verifier's ledger.
        nonce: verifier bytes chosen after the commitment.
        beacon: an optional public beacon value (:func:`parse_beacon`).

    Returns:
        (selected steps in ascending order, ``{step: exact rate}``).
    """
    hb = _head_bytes(head)
    if not step_keys:
        raise ChallengeError("TS2127", "no recorded step to sample")
    bb = parse_beacon(beacon)
    rates = {int(s): ledger.rate(k) for s, k in step_keys.items()}
    sel = [s for s in sorted(rates)
           if _draw(hb, nonce, bb, s) * rates[s].denominator < rates[s].numerator << 256]
    return sel, rates


def miss_trust(rates: Iterable[Fraction], bad: int) -> Fraction:
    """Worst case chance that no bad step is replayed: the product of the ``bad`` largest ``1 - p``.

    Args:
        rates: the per step rates.
        bad: how many steps are assumed bad.

    Returns:
        The exact probability (1 when ``bad`` is 0).

    Example:
        from fractions import Fraction
        from truestar.attest.trust import miss_trust
        assert miss_trust([Fraction(1), Fraction(1, 2), Fraction(1, 4)], 2) == Fraction(3, 8)
    """
    qs = sorted((1 - Fraction(p) for p in rates), reverse=True)
    if not 0 <= bad <= len(qs):
        raise ChallengeError("TS2127", f"bad must be between 0 and {len(qs)}, got {bad}")
    out = Fraction(1)
    for q in qs[:bad]:
        out *= q
    return out


def _keys_doc(step_keys: Mapping[int, str]) -> Dict[str, List[List[int]]]:
    by: Dict[str, List[int]] = {}
    for s, k in step_keys.items():
        by.setdefault(k, []).append(int(s))
    return {k: [list(r) for r in ranges(v)] for k, v in sorted(by.items())}


def _keys_of(doc: Mapping[str, Sequence[Sequence[int]]]) -> Dict[int, str]:
    out: Dict[int, str] = {}
    for k, rs in doc.items():
        for a, b in rs:
            for s in range(int(a), int(b)):
                if s in out:
                    raise ChallengeError("TS2127", f"step {s} has two trust keys")
                out[s] = k
    return out


def trust_report_doc(head: str, step_keys: Mapping[int, str], ledger: TrustLedger, nonce: bytes,
                     beacon: Optional[str], selected: Sequence[int], results: Sequence[Dict[str, Any]],
                     fraction: float, branch: str = "main") -> Dict[str, Any]:
    """The challenge report of a trust weighted draw (schema ``truestar.trainchallenge/1``, ``sampling``
    mode ``trust``); :func:`truestar.attest.challenge.check_report` recomputes it.

    Args:
        head: the journal head.
        step_keys: ``{step: trust key}``.
        ledger: the ledger the rates came from.
        nonce: the verifier's nonce.
        beacon: the public beacon value, or None.
        selected: the draw.
        results: per replayed step ``{"step", "ok", "detail"}``.
        fraction: the bad fraction the stated miss probability assumes.
        branch: the journal's branch.

    Returns:
        The document.
    """
    steps = sorted(int(s) for s in step_keys)
    n = len(steps)
    b = bad_steps(fraction, n)
    rates = {int(s): ledger.rate(k) for s, k in step_keys.items()}
    miss = miss_trust(rates.values(), b)
    per_key = {k: str(ledger.rate(k)) for k in sorted(set(step_keys.values()))}
    return {"schema": CHALLENGE_SCHEMA, "branch": branch, "journal_head": head, "nonce": nonce.hex(),
            "recorded": [list(r) for r in ranges(steps)], "recorded_steps": n, "k": len(selected),
            "replacement": False, "selected": list(selected), "results": list(results),
            "passed": all(r["ok"] for r in results), "failed_steps": [r["step"] for r in results if not r["ok"]],
            "bad_fraction": fraction, "bad_steps_assumed": b,
            "miss_probability": float(miss), "miss_probability_with_replacement": float(miss),
            "sampling": {"mode": "trust", "ledger": ledger.to_doc(), "ledger_digest": ledger.digest(),
                         "beacon": beacon or None, "keys": _keys_doc(step_keys), "rates": per_key,
                         "expected_replays": float(sum(rates.values(), Fraction(0))),
                         "miss_probability_exact": f"{miss.numerator}/{miss.denominator}"}}


def check_trust_report(doc: Mapping[str, Any]) -> Optional[str]:
    """Why a trust weighted challenge report is not what its own head, ledger and beacon give, or None.

    Args:
        doc: a report from :func:`trust_report_doc`.

    Returns:
        A reason string, or None when the report is consistent.
    """
    try:
        smp = doc["sampling"]
        ledger = TrustLedger.from_doc(smp["ledger"])
        if smp.get("ledger_digest") != ledger.digest():
            return "the challenge's ledger digest is not the digest of its ledger"
        step_keys = _keys_of(smp["keys"])
        recorded = [s for a, b in doc["recorded"] for s in range(int(a), int(b))]
        if sorted(step_keys) != sorted(recorded):
            return "the challenge's trust keys do not cover exactly its recorded steps"
        nonce = bytes.fromhex(doc.get("nonce") or "")
        sel, _ = select_trust(doc["journal_head"], step_keys, ledger, nonce, smp.get("beacon"))
        want = trust_report_doc(doc["journal_head"], step_keys, ledger, nonce, smp.get("beacon"), sel,
                                doc["results"], float(doc["bad_fraction"]), doc.get("branch", "main"))
    except (KeyError, TypeError, ValueError) as e:
        return f"the challenge report is malformed: {e}"
    if list(doc["selected"]) != sel:
        return "the challenge's selected steps are not the ones its journal head, ledger and beacon draw"
    if sorted(r["step"] for r in doc["results"]) != sorted(sel):
        return "the challenge's results are not one per selected step"
    for f in ("k", "passed", "failed_steps", "bad_steps_assumed", "miss_probability", "recorded_steps"):
        if doc.get(f) != want[f]:
            return f"the challenge's {f} is {doc.get(f)!r}, its own parameters give {want[f]!r}"
    for f in ("rates", "expected_replays", "miss_probability_exact"):
        if smp.get(f) != want["sampling"][f]:
            return f"the challenge's sampling {f} is {smp.get(f)!r}, its own parameters give {want['sampling'][f]!r}"
    return None
