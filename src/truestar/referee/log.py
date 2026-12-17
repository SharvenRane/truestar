"""The request log: an append only JSON Lines file a worker writes and any auditor replays.

Format ``truestar.referee.log`` version 1 (docs/REFEREE.md, request log). One JSON object per line,
UTF 8, written with sorted keys and no whitespace. Three kinds of line:

* ``{"kind": "log", "format": "truestar.referee.log", "version": 1}``: the first line, once.
* ``{"kind": "program", "id": ID, "spec": SPEC}``: a program spec (``spec.py``), written once per
  log before the first request that runs it; ``ID`` is ``program_id(SPEC)``.
* ``{"kind": "request", ...}``: one served request, fields below.

A request line holds everything a replay needs and the worker's commitment:

| field | meaning |
|---|---|
| ``id`` | the request's name, unique in the log |
| ``program`` | the program id; its spec is an earlier program line |
| ``inputs`` | per program input ``{dtype, shape, sha256, data}`` (base64 of the little endian bytes) or ``{..., file}`` (a path relative to the log's folder holding those bytes) |
| ``records`` | per op ``{op, in, out}``: the sha256 of every input and of the output (``core.tensor_hash``) |
| ``root`` | the Merkle root of the chained leaves of ``records`` (``core.trace``) |
| ``outputs`` | per program output its tensor hash |
| ``env`` | where it ran: ``device``, ``device_name``, ``vendor``, ``truestar``, ``torch``, ``mode`` |
| ``seconds`` | the worker's wall time for the run |
| ``line_sha256`` | sha256 of the canonical JSON of the line without this field |

``line_sha256`` catches a line changed after it was written by mistake (a bad copy, a hand edit);
anyone can recompute it, so it is not a signature, and a log carries no signatures (out of scope).
What binds a worker to its answer is the root: a replay that gives other bits at some op is found
by bisection over the committed leaves (``verify.py``).

Readers refuse what they do not know: a newer log version says to upgrade, an older unknown one is
never guessed at, an unknown line kind or field is an error (``LogError``, TS2600).
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import platform
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import torch

from .core import SAME_BITS, tensor_hash, trace
from .spec import SpecError, build, canonical_json, program_id

LOG_FORMAT = "truestar.referee.log"
LOG_VERSION = 1
INLINE_LIMIT = 1 << 20  # tensors up to this many bytes go inline, larger ones to the data folder

_DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
_HEADER_FIELDS = {"kind", "format", "version"}
_PROGRAM_FIELDS = {"kind", "id", "spec"}
_REQUEST_FIELDS = {"kind", "id", "program", "inputs", "records", "root", "outputs", "env", "seconds",
                   "line_sha256"}
_TENSOR_FIELDS = {"dtype", "shape", "sha256", "data", "file"}
_RECORD_FIELDS = {"op", "in", "out"}


class LogError(ValueError):
    """TS2600: a request log is refused: unreadable, an unknown format or version, a malformed
    line, or a request that names a program the log does not hold.

    Args:
        message: what is wrong, a str.
    """

    code = "TS2600"


def line_sha256(obj: Dict[str, Any]) -> str:
    """sha256 of the canonical JSON of a log line without its ``line_sha256`` field.

    Args:
        obj: the parsed line.
    """
    return hashlib.sha256(canonical_json({k: v for k, v in obj.items() if k != "line_sha256"})).hexdigest()


def _dumps(obj: Dict[str, Any]) -> str:
    return canonical_json(obj).decode("ascii")


def device_env(device: str) -> Dict[str, Any]:
    """Where a run happens: device string, device name, vendor, truestar and torch versions, mode.

    Args:
        device: "cpu" or "cuda[:i]" (a ROCm build of torch calls its GPU "cuda" too).
    """
    from .. import __version__

    if device.startswith("cpu"):
        name, vendor = (platform.processor() or platform.machine() or "cpu"), "cpu"
    else:
        idx = torch.device(device).index or 0
        name = torch.cuda.get_device_name(idx)
        vendor = "amd" if getattr(torch.version, "hip", None) else "nvidia"
    return {"device": device, "device_name": name, "vendor": vendor, "truestar": __version__,
            "torch": torch.__version__, "mode": dict(SAME_BITS)}


def encode_tensor(t: torch.Tensor, inline_limit: int = INLINE_LIMIT,
                  data_dir: Optional[str] = None, rel_to: Optional[str] = None) -> Dict[str, Any]:
    """A request log tensor entry: dtype, shape, tensor hash and the bytes (inline base64, or a
    file in ``data_dir`` named by the hash when larger than ``inline_limit``).

    Args:
        t: the tensor (float32, float16 or bfloat16).
        inline_limit: the largest byte count stored inline.
        data_dir: the folder for larger tensors; None stores every tensor inline.
        rel_to: the log's folder; ``file`` is written relative to it.
    """
    if sys.byteorder != "little":
        raise LogError("[TS2600] the request log stores little endian bytes; this machine is big endian")
    t = t.detach().contiguous().cpu()
    names = {v: k for k, v in _DTYPES.items()}
    if t.dtype not in names:
        raise LogError(f"[TS2600] a request log tensor is float32, float16 or bfloat16, got {t.dtype}")
    raw = t.reshape(-1).view(torch.uint8).numpy().tobytes() if t.numel() else b""
    ent: Dict[str, Any] = {"dtype": names[t.dtype], "shape": list(t.shape), "sha256": tensor_hash(t)}
    if data_dir is None or len(raw) <= inline_limit:
        ent["data"] = base64.b64encode(raw).decode("ascii")
    else:
        os.makedirs(data_dir, exist_ok=True)
        path = os.path.join(data_dir, ent["sha256"] + ".bin")
        if not os.path.exists(path):
            tmp = path + ".part"
            with open(tmp, "wb") as fh:
                fh.write(raw)
            os.replace(tmp, path)
        ent["file"] = os.path.relpath(path, rel_to or os.getcwd()).replace(os.sep, "/")
    return ent


def decode_tensor(ent: Dict[str, Any], base_dir: str) -> torch.Tensor:
    """The tensor a log entry holds. Raises LogError for a malformed entry or a file outside the
    log's folder; the hash is checked by the caller (``verify``), which reports a mismatch.

    Args:
        ent: the entry.
        base_dir: the log's folder (``file`` paths are relative to it).
    """
    if not isinstance(ent, dict) or set(ent) - _TENSOR_FIELDS or not {"dtype", "shape", "sha256"} <= set(ent):
        raise LogError(f"[TS2600] malformed tensor entry {sorted(ent) if isinstance(ent, dict) else ent!r}")
    if ("data" in ent) == ("file" in ent):
        raise LogError("[TS2600] a tensor entry holds exactly one of data and file")
    if ent["dtype"] not in _DTYPES:
        raise LogError(f"[TS2600] unknown tensor dtype {ent['dtype']!r}")
    shape = ent["shape"]
    if not isinstance(shape, list) or any(not isinstance(d, int) or isinstance(d, bool) or d < 0 for d in shape):
        raise LogError(f"[TS2600] bad tensor shape {shape!r}")
    if "data" in ent:
        try:
            raw = base64.b64decode(ent["data"], validate=True)
        except (ValueError, TypeError):
            raise LogError("[TS2600] tensor data is not base64") from None
    else:
        rel = ent["file"]
        if not isinstance(rel, str) or os.path.isabs(rel) or ".." in rel.replace("\\", "/").split("/"):
            raise LogError(f"[TS2600] tensor file {rel!r} must be a path inside the log's folder")
        try:
            with open(os.path.join(base_dir, rel), "rb") as fh:
                raw = fh.read()
        except OSError as exc:
            raise LogError(f"[TS2600] tensor file {rel!r} cannot be read: {exc}") from None
    dt = _DTYPES[ent["dtype"]]
    n = 1
    for d in shape:
        n *= d
    if len(raw) != n * torch.empty((), dtype=dt).element_size():
        raise LogError(f"[TS2600] tensor bytes ({len(raw)}) do not fit {ent['dtype']} {shape}")
    if n == 0:
        return torch.empty(shape, dtype=dt)
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(dt).reshape(shape).clone()


@dataclass
class LogContents:
    """A parsed request log: ``programs`` (id -> spec) and ``requests`` (the request lines, in order).

    Args:
        path: the log file.
        programs: program id -> spec.
        requests: the request lines as dicts.
    """

    path: str
    programs: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    requests: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def base_dir(self) -> str:
        """The folder relative tensor files are read from."""
        return os.path.dirname(os.path.abspath(self.path))


def _check_header(obj: Any, where: str) -> None:
    if not isinstance(obj, dict) or obj.get("kind") != "log":
        raise LogError(f"[TS2600] {where}: the first line must be the log header "
                       f'{{"kind": "log", "format": "{LOG_FORMAT}", "version": {LOG_VERSION}}}')
    if set(obj) != _HEADER_FIELDS or obj["format"] != LOG_FORMAT:
        raise LogError(f"[TS2600] {where}: not a referee request log header: {obj!r}")
    ver = obj["version"]
    if isinstance(ver, int) and not isinstance(ver, bool) and ver > LOG_VERSION:
        raise LogError(f"[TS2600] {where}: log version {ver} was written by a newer truestar (this one reads "
                       f"version {LOG_VERSION}); upgrade truestar to verify it")
    if ver != LOG_VERSION:
        raise LogError(f"[TS2600] {where}: unknown log version {ver!r}; this truestar reads version {LOG_VERSION}")


def read_log(path: str) -> LogContents:
    """Parse a request log. Raises LogError for an unreadable file, a bad header, a malformed line,
    an unknown line kind or field, a program line whose id is not its spec's, a repeated request
    id, or a request whose program has not appeared before it. Per request integrity (line hash,
    input hashes, the root) is checked by ``verify``, so one bad request does not hide the others.

    Args:
        path: the log file.
    """
    out = LogContents(path)
    try:
        fh = open(path, "r", encoding="utf-8")
    except OSError as exc:
        raise LogError(f"[TS2600] cannot read request log {path}: {exc}") from None
    seen: set = set()
    header = False
    with fh:
        for n, line in enumerate(fh, 1):
            where = f"{os.path.basename(path)} line {n}"
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise LogError(f"[TS2600] {where}: not JSON ({exc.msg})") from None
            if not header:
                _check_header(obj, where)
                header = True
                continue
            kind = obj.get("kind") if isinstance(obj, dict) else None
            if kind == "program":
                if set(obj) != _PROGRAM_FIELDS:
                    raise LogError(f"[TS2600] {where}: a program line has fields {sorted(_PROGRAM_FIELDS)}")
                try:
                    pid = program_id(obj["spec"])
                except SpecError as exc:
                    raise LogError(f"[TS2600] {where}: program spec refused: {exc}") from None
                if pid != obj["id"]:
                    raise LogError(f"[TS2600] {where}: program id {str(obj['id'])[:12]} is not the hash of its "
                                   f"spec ({pid[:12]})")
                out.programs[pid] = obj["spec"]
            elif kind == "request":
                if set(obj) != _REQUEST_FIELDS:
                    extra, missing = sorted(set(obj) - _REQUEST_FIELDS), sorted(_REQUEST_FIELDS - set(obj))
                    raise LogError(f"[TS2600] {where}: request fields: unknown {extra}, missing {missing}")
                if obj["program"] not in out.programs:
                    raise LogError(f"[TS2600] {where}: request {obj['id']!r} runs program "
                                   f"{str(obj['program'])[:12]}, which no earlier line defines")
                if obj["id"] in seen:
                    raise LogError(f"[TS2600] {where}: request id {obj['id']!r} is used twice")
                seen.add(obj["id"])
                if not isinstance(obj["records"], list) or any(
                        not isinstance(r, dict) or set(r) != _RECORD_FIELDS for r in obj["records"]):
                    raise LogError(f"[TS2600] {where}: records are a list of {{op, in, out}}")
                out.requests.append(obj)
            else:
                raise LogError(f"[TS2600] {where}: unknown line kind {kind!r}")
    if not header:
        raise LogError(f"[TS2600] {os.path.basename(path)} is empty: not a request log")
    return out


def n_lines(path: str) -> int:
    """The number of non empty lines of a file (0 when it does not exist).

    Args:
        path: the file.
    """
    if not os.path.exists(path):
        return 0
    with open(path, "r", encoding="utf-8") as fh:
        return sum(1 for line in fh if line.strip())


class RequestLog:
    """Append requests to a log file: the header on first use, each program spec once, then one
    request line per ``record`` call.

        log = RequestLog("requests.jsonl")
        log.record(spec, {"x": x}, device="cuda:0")      # runs, commits, appends one line

    Args:
        path: the log file (created with its header when missing or empty).
        inline_limit: tensors larger than this many bytes go to ``<log>.data/`` beside the log.
    """

    def __init__(self, path: str, inline_limit: int = INLINE_LIMIT):
        self.path = path
        self.inline_limit = inline_limit
        self._programs: Dict[str, Any] = {}
        self._ids: set = set()
        if n_lines(path):
            have = read_log(path)
            self._programs = {pid: None for pid in have.programs}
            self._ids = {r["id"] for r in have.requests}
        else:
            self._append({"kind": "log", "format": LOG_FORMAT, "version": LOG_VERSION})
        self._built: Dict[str, Any] = {}

    def _append(self, obj: Dict[str, Any]) -> None:
        with open(self.path, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(_dumps(obj) + "\n")

    def program(self, spec: Dict[str, Any]):
        """(program id, built Program) for ``spec``, writing its program line the first time.

        Args:
            spec: a program spec.
        """
        pid = program_id(spec)
        if pid not in self._programs:
            self._append({"kind": "program", "id": pid, "spec": spec})
            self._programs[pid] = None
        if pid not in self._built:
            self._built[pid] = build(spec)
        return pid, self._built[pid]

    def record(self, spec: Dict[str, Any], inputs: Dict[str, torch.Tensor], device: str = "cpu",
               request_id: Optional[str] = None,
               tamper: Optional[Callable[[int, torch.Tensor], torch.Tensor]] = None) -> Dict[str, Any]:
        """Run ``spec`` on ``inputs`` on ``device`` in same bits mode, commit to its trace and
        append the request line. Returns the line (with the program outputs' tensors under the
        extra key ``values``, not written to the log).

        Args:
            spec: the program spec.
            inputs: program input name -> tensor (every declared input, nothing else).
            device: "cpu" or "cuda[:i]".
            request_id: the request's name, default "r" plus the request count.
            tamper: as ``core.trace`` (a faulty worker, for demos and tests).
        """
        pid, prog = self.program(spec)
        names = [i["name"] for i in spec["inputs"]]
        if sorted(inputs) != sorted(names):
            raise LogError(f"[TS2600] the program takes inputs {names}, got {sorted(inputs)}")
        rid = request_id if request_id is not None else f"r{len(self._ids):06d}"
        if rid in self._ids:
            raise LogError(f"[TS2600] request id {rid!r} is already in the log")
        tr = trace(prog, inputs, device, tamper=tamper)
        base = os.path.dirname(os.path.abspath(self.path))
        data_dir = os.path.abspath(self.path) + ".data"
        ent = {n: encode_tensor(inputs[n], self.inline_limit, data_dir, base) for n in names}
        out_names = spec["outputs"]
        by_write = {op.writes: k for k, op in enumerate(prog.ops)}
        line = {"kind": "request", "id": rid, "program": pid, "inputs": ent,
                "records": [dict(r) for r in tr.records], "root": tr.root,
                "outputs": {o: tr.records[by_write[o]]["out"] for o in out_names},
                "env": device_env(device), "seconds": round(tr.seconds, 6)}
        line["line_sha256"] = line_sha256(line)
        self._append(line)
        self._ids.add(rid)
        return dict(line, values={o: tr.values[o] for o in out_names})


def write_demo_log(path: str, n_requests: int = 2, tamper_request: Optional[int] = None,
                   tamper_op: int = 2, rows: int = 64, width: int = 1000, device: str = "cpu") -> List[str]:
    """Write a small log of the demo program on ``device`` (portable inputs, one per request); with
    ``tamper_request`` that request's op ``tamper_op`` gets one ulp of one element changed, as a
    faulty worker would. Returns the request ids.

    Args:
        path: the log file (appended to when it exists).
        n_requests: how many requests.
        tamper_request: the index of the request to tamper with, or None.
        tamper_op: the op changed in that request.
        rows: rows of every input.
        width: the program's width.
        device: where the requests are recorded, "cpu" (default) or "cuda[:i]".
    """
    from ..fingerprint.models import portable_normal
    from .spec import demo_spec

    log, spec, ids = RequestLog(path), demo_spec(width), []
    for k in range(n_requests):
        x = {"x": portable_normal(k, 0, (rows, width)) * 3}
        tam = one_ulp(tamper_op) if k == tamper_request else None
        ids.append(log.record(spec, x, device, tamper=tam)["id"])
    return ids


def one_ulp(at: int, element: int = 7) -> Callable[[int, torch.Tensor], torch.Tensor]:
    """A tamper function for ``trace``: flips the lowest bit of one element of op ``at``'s output.

    Args:
        at: the op index.
        element: the flat index of the element changed.
    """
    def tamper(i: int, y: torch.Tensor) -> torch.Tensor:
        if i != at:
            return y
        y = y.clone()
        flat = y.reshape(-1)
        bits = {4: torch.int32, 2: torch.int16}[flat.element_size()]
        flat.view(bits)[element % flat.numel()] ^= 1
        return y
    return tamper
