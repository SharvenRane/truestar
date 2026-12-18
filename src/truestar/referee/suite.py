"""The cross device audit suite: record a fixed set of request logs on one device, verify them on
another, and check every verdict against what was planted (docs/REFEREE.md, "The audit suite").

    truestar referee suite record l40s --device cuda:0        # on the worker's GPU
    truestar referee suite verify l40s --device cpu           # anywhere else: a CPU, another GPU, AMD

A suite folder holds one request log per program plus ``suite.json``, the manifest: where it was
recorded (``env``: device, device name, vendor, versions) and, per request, the op where the
recorder planted a one ulp change (``planted``, or null for an honest request). Verify replays every
request on its device and checks:

* an honest request agrees, bit for bit;
* a planted request is named at its planted op with culprit ``log``, by Merkle bisection over the
  committed leaves and one op rerun on the CPU.

``plant_replay`` (``--plant-replay K``) also plants a one ulp fault in the verifying device's own
replay at op K (another element than the recorder's), as a faulty auditor would have: then an honest
request must diverge at op K with culprit ``replay``, a request planted before K still names the
log, one planted at K names ``both``, and one planted after K names the replay at K. So one run shows
the bisection settles a dispute in either direction, across devices.

Any verdict that is not the expected one is reported with its first divergent op: for two vendors
(06-09, NVIDIA against AMD) that op is the finding, the first op of the program whose bits differ.
Exit codes of the command: 0 every verdict as expected, 1 at least one is not, 2 usage error.

The programs (``cases``): the demo; float32 chains of 16 and 64 ops (and 16 ops at 1024 x 4096 in
the full suite); every spec operation in float32, float16 and bfloat16; two layer MLPs with exact
products in float16, bfloat16 and TF32 (spec version 2); a small IR model logged node by node; and,
on request, the caller's own ``.tstar`` model with its inputs. ``quick`` shrinks every shape so the
whole suite records and verifies on a CPU in about a minute.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from .log import LogError, device_env, one_ulp

SUITE_FORMAT = "truestar.referee.suite"
SUITE_VERSION = 1
MANIFEST = "suite.json"
RECORD_ELEMENT = 7   # the element a recorder's planted change flips (log.one_ulp's default)
REPLAY_ELEMENT = 11  # the element a planted replay fault flips: another one, so a dispute at one op names both

Case = Tuple[str, Dict[str, Any], List[Tuple[str, Dict[str, torch.Tensor], Optional[int]]]]


def resolve_device(device: str) -> str:
    """``auto`` becomes ``cuda:0`` when torch sees a GPU (NVIDIA, or AMD on a ROCm build), else ``cpu``.

    Args:
        device: "auto", "cpu" or "cuda[:i]".
    """
    if device == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    return device


def every_op_spec(dtype: str = "float32") -> Dict[str, Any]:
    """One program with every unary, binary, reduction, softmax and layer norm operation of the spec.

    Args:
        dtype: "float32", "float16" or "bfloat16".
    """
    from .spec import make_spec

    return make_spec(
        [("x", ["M", 64], dtype), ("w", [64], dtype), ("b", [64], dtype)],
        [("u", "u0", ["exp", ["neg", ["abs", "x"]]]),
         ("v", "u1", ["log", ["add", "u0", ["const", 1.0]]]),
         ("s", "u2", ["sqrt", ["add", ["rsqrt", ["add", "u1", ["const", 0.5]]], ["relu", "x"]]]),
         ("t", "u3", ["tanh", ["sub", ["sigmoid", "u2"], ["div", "x", ["const", 3.0]]]]),
         ("m", "u4", ["maximum", ["minimum", "u3", "x"], ["scale", "u2", 0.25]]),
         ("ln", "u5", ["layer_norm", ["mul", "u4", "x"], "w", "b", 1e-5]),
         ("sm", "u6", ["softmax", "u5", -1]),
         ("mx", "u7", ["max", "u6", 1, True]),
         ("mn", "u8", ["min", ["sub", "u6", "u7"], 1, False]),
         ("me", "u9", ["mean", "u5", -1, False]),
         ("su", "u10", ["sum", ["mul", "u6", "x"], 1, False])],
        ["u8", "u9", "u10"])


def ir_model(dtype: torch.dtype = torch.float16, width: int = 48, hidden: int = 80):
    """A small IR model (linear with bias, silu, a constant scale, a product, layer norm, softmax, row
    sums and a row max), the stand in for a user's ``.tstar`` program.

    Args:
        dtype: torch.float16 or torch.bfloat16.
        width: the input width.
        hidden: the hidden width.
    """
    from .. import ir
    from ..fingerprint.models import portable_normal

    b = ir.Builder("suite_mlp")
    b.symbol("B")
    x = b.input("x.in", dtype, ("B", width))
    w1 = b.param("fc1.weight", (portable_normal(211, 0, (hidden, width)) * 0.1).to(dtype))
    b1 = b.param("fc1.bias", (portable_normal(212, 0, (hidden,)) * 0.1).to(dtype))
    w2 = b.param("w2", (portable_normal(213, 0, (hidden, width)) * 0.1).to(dtype))
    h = b.op("linear", x, w1, b1)
    a = b.op("mul", b.op("sigmoid", h), h)
    a2 = b.op("mul", a, b.op("full", shape=[], value=0.5, dtype=dtype))
    y = b.op("matmul", a2, w2)
    ln = b.op("layer_norm", y, None, None, normalized_shape=[width], eps=1e-5)
    s = b.op("sum", b.op("softmax", ln, dim=-1), dims=[1], keepdim=False)
    return b.build([s, b.op("amax", y, dims=[-1], keepdim=True)])


def _model_case(path: str, inputs_path: str, tf32: bool) -> Case:
    """The caller's ``.tstar`` model, one honest request and one planted at its middle op."""
    import numpy as np

    from ..ir import serialize
    from .irspec import ir_inputs

    with np.load(inputs_path, allow_pickle=False) as z:
        x = {k: torch.from_numpy(np.ascontiguousarray(z[k])) for k in z.files}
    spec, req = ir_inputs(serialize.load(path).program, x, tf32)
    mid = len(spec["ops"]) // 2
    return ("model", spec, [("model0", req, None), ("model_cheat", req, mid)])


def cases(quick: bool = False, model: Optional[Tuple[str, str]] = None, tf32: bool = False) -> List[Case]:
    """The suite's programs: (log name, spec, [(request id, inputs, planted op or None)]).

    Args:
        quick: small shapes (a CPU run in about a minute); default the full shapes of docs/REFEREE.md.
        model: (``.tstar`` path, ``.npz`` inputs) of the caller's model to add, or None.
        tf32: let the caller's model's float32 products round to TF32.
    """
    from ..fingerprint.models import portable_normal
    from .irspec import ir_inputs
    from .spec import chain_spec, demo_spec, mlp_spec

    w = 256 if quick else 1000
    rows = 16 if quick else 64

    def xs(k, r, wd, s=1.0):
        return {"x": portable_normal(k, 0, (r, wd)) * s}

    out: List[Case] = [
        ("demo", demo_spec(w), [(f"d{k}", xs(k, rows, w, 3.0), None) for k in range(2 if quick else 4)]
         + [("d_cheat", xs(9, rows, w, 3.0), 2)]),
        ("chain16", chain_spec(16, w), [("c0", xs(20, rows, w), None), ("c_cheat", xs(21, rows, w), 8)]),
        ("chain64", chain_spec(64, w), [("c0", xs(30, rows, w), None), ("c_cheat", xs(31, rows, w), 63)]),
    ]
    if not quick:
        out.append(("chain16w4096", chain_spec(16, 4096), [("c0", xs(40, 1024, 4096), None)]))
    for dt in ("float32", "float16", "bfloat16"):
        td = getattr(torch, dt)

        def ox(k, td=td):
            return {"x": portable_normal(k, 0, (37, 64)).to(td), "w": portable_normal(k + 1, 0, (64,)).to(td),
                    "b": portable_normal(k + 2, 0, (64,)).to(td)}
        out.append((f"ops_{dt}", every_op_spec(dt), [("o0", ox(50), None), ("o1", ox(60), None),
                                                    ("o_cheat", ox(70), 5)]))
    shapes = [(64, 48)] if quick else [(200, 136), (1024, 4096)]
    for dt, tf in (("float16", False), ("bfloat16", False), ("float32", True)):
        td = getattr(torch, dt)
        for j, (wd, hd) in enumerate(shapes):
            def mx(k, wd=wd, hd=hd, td=td):
                return {"x": portable_normal(k, 0, (33, wd)).to(td),
                        "w1": (portable_normal(k + 1, 0, (wd, hd)) * 0.1).to(td),
                        "w2": (portable_normal(k + 2, 0, (hd, wd)) * 0.1).to(td)}
            reqs = [("m0", mx(80), None), ("m1", mx(90), None), ("m_cheat", mx(95), 2)] if j == 0 else \
                [("m0", mx(100), None)]
            out.append((f"mlp_{dt}" if j == 0 else f"mlp_big_{dt}", mlp_spec(wd, hd, dt, tf), reqs))
    for dt in ("float16", "bfloat16"):
        prog = ir_model(getattr(torch, dt))
        reqs = []
        for rid, k, plant in (("i0", 120, None), ("i1", 121, None), ("i_cheat", 122, 3)):
            spec, req = ir_inputs(prog, {"x.in": portable_normal(k, 0, (rows, 48)).to(getattr(torch, dt))})
            reqs.append((rid, req, plant))
        out.append((f"ir_mlp_{dt}", spec, reqs))
    if model is not None:
        out.append(_model_case(model[0], model[1], tf32))
    return out


def record_suite(outdir: str, device: str = "cpu", quick: bool = False, model: Optional[Tuple[str, str]] = None,
                 tf32: bool = False, progress: Optional[Callable[[str], None]] = None) -> Dict[str, Any]:
    """Record every case into ``outdir`` (one log per program, then ``suite.json``); returns the manifest.

    Args:
        outdir: the suite folder, created when missing; it must not hold a suite already.
        device: where the requests run, "cpu", "cuda[:i]" or "auto".
        quick: small shapes.
        model: (``.tstar`` path, ``.npz`` inputs) of a model to add, or None.
        tf32: let that model's float32 products round to TF32.
        progress: called with one line per recorded request, or None.
    """
    from .log import RequestLog

    device = resolve_device(device)
    os.makedirs(outdir, exist_ok=True)
    if os.path.exists(os.path.join(outdir, MANIFEST)):
        raise LogError(f"[TS2600] {outdir} holds a suite already ({MANIFEST}); record into an empty folder")
    t0 = time.perf_counter()
    logs: Dict[str, Dict[str, Any]] = {}
    for name, spec, reqs in cases(quick, model, tf32):
        path = os.path.join(outdir, name + ".jsonl")
        log = RequestLog(path)
        exp = {}
        for rid, x, plant in reqs:
            line = log.record(spec, x, device, rid, tamper=None if plant is None else one_ulp(plant, RECORD_ELEMENT))
            exp[rid] = {"planted": plant, "ops": len(line["records"])}
            if progress:
                progress(f"{name}/{rid}: {len(line['records'])} ops, {line['seconds'] * 1e3:.1f} ms"
                         + (f", planted at op {plant}" if plant is not None else ""))
        logs[name] = exp
    man = {"format": SUITE_FORMAT, "version": SUITE_VERSION, "env": device_env(device), "quick": bool(quick),
           "seconds": round(time.perf_counter() - t0, 3), "logs": logs}
    with open(os.path.join(outdir, MANIFEST), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(man, fh, indent=1, sort_keys=True)
        fh.write("\n")
    return man


def read_manifest(suite_dir: str) -> Dict[str, Any]:
    """The suite's manifest; LogError (TS2600) when it is missing or not a suite this version reads.

    Args:
        suite_dir: the suite folder.
    """
    p = os.path.join(suite_dir, MANIFEST)
    try:
        with open(p, encoding="utf-8") as fh:
            man = json.load(fh)
    except (OSError, ValueError) as exc:
        raise LogError(f"[TS2600] cannot read the suite manifest {p}: {exc}") from exc
    if not isinstance(man, dict) or man.get("format") != SUITE_FORMAT:
        raise LogError(f"[TS2600] {p} is not a {SUITE_FORMAT} manifest")
    if man.get("version") != SUITE_VERSION:
        raise LogError(f"[TS2600] {p} is suite version {man.get('version')}; this Truestar reads version "
                       f"{SUITE_VERSION}")
    if not isinstance(man.get("logs"), dict) or not man["logs"]:
        raise LogError(f"[TS2600] {p} lists no logs")
    return man


def expected(planted: Optional[int], n_ops: int, plant_replay: Optional[int]) -> Tuple[str, Optional[int],
                                                                                         Optional[str]]:
    """(status, op, culprit) a request must get: see the module docstring.

    Args:
        planted: the op the recorder changed, or None.
        n_ops: the program's op count.
        plant_replay: the op the verifier's own replay changes, or None.
    """
    p = plant_replay if plant_replay is not None and 0 <= plant_replay < n_ops else None
    if p is None:
        return ("agree", None, None) if planted is None else ("diverges", planted, "log")
    if planted is None or planted > p:
        return ("diverges", p, "replay")
    if planted < p:
        return ("diverges", planted, "log")
    return ("diverges", p, "both")


@dataclass
class SuiteResult:
    """The verify of one suite on one device.

    Args:
        recorded: the recorder's env (device, device name, vendor, versions).
        verified: the verifier's env.
        rows: one dict per request: log, request, want, got (the verify verdict), ok.
        plant_replay: the op the verifier's replay was changed at, or None.
        seconds: wall time.
    """

    recorded: Dict[str, Any]
    verified: Dict[str, Any]
    rows: List[Dict[str, Any]] = field(default_factory=list)
    plant_replay: Optional[int] = None
    seconds: float = 0.0

    @property
    def ok(self) -> int:
        """Requests whose verdict is the expected one."""
        return sum(1 for r in self.rows if r["ok"])

    @property
    def bad(self) -> List[Dict[str, Any]]:
        """Requests whose verdict is not the expected one."""
        return [r for r in self.rows if not r["ok"]]

    def first_divergent_ops(self) -> Dict[str, Dict[str, Any]]:
        """Per log with an unexpected verdict, the first one: the request, its status and the first op
        whose bits differ between the recording and the verifying device (the 06-09 answer)."""
        out: Dict[str, Dict[str, Any]] = {}
        for r in self.bad:
            got = r["got"]
            out.setdefault(r["log"], {"request": r["request"], "status": got["status"], "op_index": got["op_index"],
                                      "op": got["op"], "culprit": got["culprit"], "detail": got["detail"]})
        return out

    def as_dict(self) -> Dict[str, Any]:
        """JSON ready."""
        return {"recorded": self.recorded, "verified": self.verified, "plant_replay": self.plant_replay,
                "requests": len(self.rows), "as_expected": self.ok, "not_as_expected": len(self.bad),
                "first_divergent_ops": self.first_divergent_ops(), "seconds": round(self.seconds, 3),
                "rows": self.rows}

    def summary(self) -> str:
        """One line for people."""
        rec, ver = self.recorded, self.verified
        planted = sum(1 for r in self.rows if r["want"]["status"] == "diverges")
        return (f"suite recorded on {rec.get('device_name')} ({rec.get('vendor')}, {rec.get('device')}), verified on "
                f"{ver.get('device_name')} ({ver.get('vendor')}, {ver.get('device')})"
                + (f" with a replay fault planted at op {self.plant_replay}" if self.plant_replay is not None else "")
                + f": {self.ok} of {len(self.rows)} as expected ({planted} named at their planted op), "
                f"{len(self.bad)} not, {self.seconds:.1f} s")


def verify_suite(suite_dir: str, device: str = "cpu", plant_replay: Optional[int] = None,
                 logs: Optional[Sequence[str]] = None,
                 progress: Optional[Callable[[str], None]] = None) -> SuiteResult:
    """Verify every log of a suite on ``device`` and check each verdict (module docstring).

    Args:
        suite_dir: the suite folder (``suite.json`` plus the logs).
        device: where to replay, "cpu", "cuda[:i]" or "auto".
        plant_replay: plant a one ulp fault in this device's replay at this op, or None.
        logs: only these logs (by name), default all.
        progress: called with one line per request, or None.
    """
    from .verify import verify_log

    device = resolve_device(device)
    man = read_manifest(suite_dir)
    names = list(man["logs"])
    if logs:
        missing = [n for n in logs if n not in man["logs"]]
        if missing:
            raise LogError(f"[TS2600] no log named {missing} in the suite {suite_dir}")
        names = [n for n in names if n in set(logs)]
    tam = None if plant_replay is None else one_ulp(plant_replay, REPLAY_ELEMENT)
    res = SuiteResult(man.get("env") or {}, device_env(device), plant_replay=plant_replay)
    t0 = time.perf_counter()
    for name in names:
        exp = man["logs"][name]
        got = {r.request: r for r in verify_log(os.path.join(suite_dir, name + ".jsonl"), device, replay_tamper=tam)}
        for rid, e in exp.items():
            status, op, culprit = expected(e.get("planted"), int(e.get("ops", 0)), plant_replay)
            want = {"status": status, "op_index": op, "culprit": culprit}
            r = got.get(rid)
            g = r.as_dict() if r is not None else {"request": rid, "status": "missing", "op_index": None, "op": None,
                                                   "culprit": None, "detail": "not in the log", "replay_seconds": 0.0}
            ok = (g["status"], g["op_index"], g["culprit"]) == (status, op, culprit)
            res.rows.append({"log": name, "request": rid, "want": want, "got": g, "ok": ok})
            if progress:
                progress(f"{name}/{rid}: {g['status']}" + (f" at op {g['op_index']} ({g['op']}), culprit {g['culprit']}"
                                                          if g["status"] == "diverges" else "")
                         + ("" if ok else f"  NOT AS EXPECTED (want {status}"
                            + (f" at op {op}, culprit {culprit})" if op is not None else ")")))
    res.seconds = time.perf_counter() - t0
    return res
