"""Standalone verify: replay a logged request on a CPU (or any CUDA device) and say whether it agrees.

``verify_log(path, device)`` needs only the request log (``log.py``): the program spec, the inputs
and the worker's per op hashes are in it. For each request it

1. checks the line itself: its ``line_sha256``, its program, its input bytes against their hashes,
   that its records rebuild its committed root, and that its outputs are its records' outputs;
2. replays the program on ``device`` in same bits mode (``core.trace``);
3. on equal roots reports ``agree``; on differing roots runs the referee game of ``core.dispute``
   between the replay and the logged trace: Merkle bisection over the committed leaves to the
   first differing op, then that one op rerun on the CPU from the replay's inputs, which carry the
   hashes both sides agreed on.

The verdict names the op and who differs from the CPU rerun: the log (``culprit: log``, the worker
computed that op wrong or the log was changed), this device (``culprit: replay``, the verifying
device itself is off at that op), or both. Bits are compared exactly; there is no tolerance.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

from .core import Trace, _leaf_hash, dispute, merkle_root, start_hash, tensor_hash, trace
from .log import LogContents, LogError, decode_tensor, device_env, line_sha256, read_log
from .spec import SpecError, build

STATUSES = ("agree", "diverges", "log_inconsistent", "refused")
_BUILT: Dict[str, Any] = {}  # program id -> built program: each program compiles once per process


@dataclass
class VerifyResult:
    """The verdict on one logged request.

    Args:
        request: the request id.
        status: "agree", "diverges" (bits differ at ``op``), "log_inconsistent" (the line fails a
            check of its own) or "refused" (its program cannot be built or run here).
        device: the device the replay ran on.
        op_index: the first divergent op's index, or None.
        op: its name, or None.
        culprit: "log", "replay" or "both" when status is "diverges", else None.
        rounds: bisection rounds.
        hashes_exchanged: hashes revealed by the two sides during the game.
        replay_seconds: wall time of the replay.
        referee_seconds: wall time of the one op CPU rerun.
        detail: why, in one sentence.
        notes: version and environment remarks.
    """

    request: str
    status: str
    device: str
    op_index: Optional[int] = None
    op: Optional[str] = None
    culprit: Optional[str] = None
    rounds: int = 0
    hashes_exchanged: int = 0
    replay_seconds: float = 0.0
    referee_seconds: float = 0.0
    detail: str = ""
    notes: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        """The verdict as a JSON ready dict."""
        return {"request": self.request, "status": self.status, "device": self.device,
                "op_index": self.op_index, "op": self.op, "culprit": self.culprit, "rounds": self.rounds,
                "hashes_exchanged": self.hashes_exchanged, "replay_seconds": round(self.replay_seconds, 6),
                "referee_seconds": round(self.referee_seconds, 6), "detail": self.detail, "notes": list(self.notes)}

    def text(self) -> str:
        """One line for people."""
        head = f"{self.request}: {self.status.upper()}"
        if self.status == "diverges":
            head += (f" at op {self.op_index} ({self.op}), culprit {self.culprit}; {self.rounds} bisection rounds, "
                     f"{self.hashes_exchanged} hashes, replay {self.replay_seconds * 1e3:.1f} ms, CPU rerun "
                     f"{self.referee_seconds * 1e3:.1f} ms")
        elif self.status == "agree":
            head += f" (replay {self.replay_seconds * 1e3:.1f} ms on {self.device})"
        tail = f". {self.detail}" if self.detail and self.status != "agree" else ""
        notes = "".join(f"\n    note: {n}" for n in self.notes)
        return head + tail + notes


def logged_trace(req: Dict[str, Any], prog, inputs) -> Trace:
    """The worker's trace as the log commits it: its records, the leaves they chain to from the
    program inputs, and its root (no values: the log holds hashes only).

    Args:
        req: the request line.
        prog: the built program.
        inputs: the decoded program inputs.
    """
    prev, leaves = start_hash(prog, inputs), []
    for i, r in enumerate(req["records"]):
        prev = _leaf_hash(prev, i, str(r.get("op", "")), list(r.get("in", [])), str(r.get("out", "")))
        leaves.append(prev)
    return Trace(req.get("env", {}).get("device", "?"), [dict(r) for r in req["records"]], leaves, req["root"], {})


def _self_check(req: Dict[str, Any], prog, inputs, spec) -> Optional[str]:
    """Why the line is not consistent with itself, or None."""
    if line_sha256(req) != req.get("line_sha256"):
        return "line_sha256 does not match the line: it was changed after it was written"
    recs = req["records"]
    if len(recs) != len(prog.ops):
        return f"{len(recs)} records for a program of {len(prog.ops)} ops"
    for i, (r, op) in enumerate(zip(recs, prog.ops)):
        if r["op"] != op.name:
            return f"record {i} names op {r['op']!r}, the program has {op.name!r}"
    tr = logged_trace(req, prog, inputs)
    if merkle_root(tr.leaves) != req["root"]:
        return "its records do not rebuild its committed root"
    by_write = {op.writes: i for i, op in enumerate(prog.ops)}
    want = {o: recs[by_write[o]]["out"] for o in spec["outputs"]}
    if req["outputs"] != want:
        return "its outputs are not the outputs its records commit to"
    return None


def verify_request(req: Dict[str, Any], programs: Dict[str, Dict[str, Any]], device: str = "cpu",
                   base_dir: str = ".", cache: Optional[Dict[str, Any]] = None,
                   replay_tamper: Optional[Callable[[int, Any], Any]] = None) -> VerifyResult:
    """Verify one request line (see the module docstring).

    Args:
        req: the request line.
        programs: program id -> spec (from ``read_log``).
        device: where the replay runs, "cpu" or "cuda[:i]".
        base_dir: the log's folder (tensor files are relative to it).
        cache: program id -> built program, shared across calls so each program compiles once.
        replay_tamper: a planted fault of the verifying device, as ``core.trace``'s tamper (op index,
            output) to output, or None; for drills that show a faulty verifier is named.
    """
    rid = str(req.get("id"))
    spec = programs.get(req.get("program"))
    if spec is None:
        return VerifyResult(rid, "log_inconsistent", device, detail="its program is not in the log")
    cache = cache if cache is not None else {}
    try:
        prog = cache.get(req["program"]) or build(spec)
        cache[req["program"]] = prog
    except SpecError as exc:
        return VerifyResult(rid, "refused", device, detail=f"its program does not build here: {exc}")
    names = [i["name"] for i in spec["inputs"]]
    if not isinstance(req["inputs"], dict) or sorted(req["inputs"]) != sorted(names):
        return VerifyResult(rid, "log_inconsistent", device, detail=f"inputs {sorted(req['inputs'])} are not the "
                            f"program's {names}")
    inputs = {}
    for n in names:
        try:
            t = decode_tensor(req["inputs"][n], base_dir)
        except LogError as exc:
            return VerifyResult(rid, "log_inconsistent", device, detail=f"input {n!r}: {exc}")
        if tensor_hash(t) != req["inputs"][n]["sha256"]:
            return VerifyResult(rid, "log_inconsistent", device,
                                detail=f"input {n!r}: its bytes do not match its sha256")
        inputs[n] = t
    why = _self_check(req, prog, inputs, spec)
    if why:
        return VerifyResult(rid, "log_inconsistent", device, detail=why)
    notes = []
    here = device_env(device)
    env = req.get("env") or {}
    if env.get("truestar") != here["truestar"]:
        notes.append(f"logged with truestar {env.get('truestar')}, replayed with {here['truestar']}: a declared bit "
                     f"change between releases can explain a divergence (CHANGELOG)")
    if env.get("mode") != here["mode"]:
        notes.append(f"logged in mode {env.get('mode')}, replayed in {here['mode']}")
    try:
        if replay_tamper is None:
            mine = trace(prog, inputs, device)
        else:
            mine = trace(prog, inputs, device, tamper=replay_tamper)
    except Exception as exc:  # a kernel the device cannot compile or run
        return VerifyResult(rid, "refused", device, detail=f"replay failed on {device}: {type(exc).__name__}: {exc}",
                            notes=notes)
    if mine.root == req["root"]:
        return VerifyResult(rid, "agree", device, replay_seconds=mine.seconds, hashes_exchanged=2, notes=notes)
    theirs = logged_trace(req, prog, inputs)
    v = dispute(prog, mine, theirs, inputs)
    culprit = {"challenger": "log", "claimer": "replay", "both": "both"}.get(v.wrong, "both")
    detail = {"log": "the logged output of this op is not what same bits gives (the replay and the CPU rerun "
                     "agree with each other)",
              "replay": f"this device's replay of this op differs from the CPU rerun, which agrees with the log: "
                        f"{device} is off at this op",
              "both": "the log and the replay both differ from the CPU rerun"}[culprit]
    return VerifyResult(rid, "diverges", device, v.op_index, v.op, culprit, v.rounds, v.hashes_exchanged,
                        mine.seconds, v.referee_seconds, f"{detail}. {v.detail}", notes)


def verify_log(path: str, device: str = "cpu", requests: Optional[Sequence[str]] = None,
               replay_tamper: Optional[Callable[[int, Any], Any]] = None) -> List[VerifyResult]:
    """Verify every request of a log (or the ones named), replaying on ``device``. Raises LogError
    when the file is not a readable request log; each request gets its own verdict otherwise.

    Args:
        path: the request log.
        device: "cpu" or "cuda[:i]".
        requests: request ids to verify, default all.
        replay_tamper: as ``verify_request``.
    """
    log: LogContents = read_log(path)
    reqs = log.requests
    if requests:
        want = list(requests)
        known = {r["id"] for r in reqs}
        missing = [r for r in want if r not in known]
        if missing:
            raise LogError(f"[TS2600] no request named {missing} in {path}")
        reqs = [r for r in reqs if r["id"] in set(want)]
    if len(_BUILT) > 64:
        _BUILT.clear()
    out = []
    for r in reqs:
        out.append(verify_request(r, log.programs, device, log.base_dir, _BUILT, replay_tamper))
    return out
