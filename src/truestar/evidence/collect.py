"""Collect the evidence for one `.tstar` artifact: read and verify every input, compare outputs.

Inputs, recognized by content (the extension only decides which reader is tried first):

* conform golden bundles (`.tsgold`, docs/CONFORM.md): the certified evidence. Each one holds the
  inputs, the float64 expected outputs, the per element bound, the relative L2 threshold and, per
  runtime that ran, its outputs and environment fingerprint. One bundle is one machine run.
* recordings (`.tsrec`, docs/RECORD_DIFF.md): PyTorch side context (the model as trained), listed
  with their environment and output hash. They are never part of the certified tables.
* cross chip fingerprint files (`truestar fingerprint --json`, docs/CROSS_CHIP.md): context too.

Nothing here runs a model: every number comes from the files, so the report can be rebuilt on any
machine from the same files and gives the same bytes for the same date.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import re
import zipfile
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ORG = "Mistiq LLC"
TITLE = "Reproducibility Evidence Report"
BUNDLE, RECORDING, FINGERPRINT, ARTIFACT = "conform bundle", "recording", "fingerprint", "artifact"
FINDING_CODES = ("TS711", "TS712", "TS713", "TS714", "TS715")


class EvidenceError(Exception):
    """An input cannot be used at all: missing, damaged, of an unknown kind, or the artifact is not
    a Truestar `.tstar` file. `code` is the truestar code (TS710, TS632, TS065)."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def file_sha256(path: str) -> Tuple[str, int]:
    """The sha256 hex digest and the size in bytes of a file.

    Args:
        path: the file to hash.
    """
    h = hashlib.sha256()
    n = 0
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
            n += len(chunk)
    return h.hexdigest(), n


def _json_hash(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _arrays_digest(arrays: Sequence[np.ndarray]) -> str:
    """sha256 over dtype, shape and raw bytes of each array, in order: equal digests mean the same
    bits for every sample."""
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(f"{a.dtype.str}{list(a.shape)};".encode())
        h.update(a.tobytes())
    return h.hexdigest()


def _num(x: float) -> Optional[float]:
    x = float(x)
    if np.isnan(x):
        return None
    return x if np.isfinite(x) else (1e308 if x > 0 else -1e308)


# ----------------------------------------------------------------------------- data


@dataclass
class InputFile:
    """One input of the report (artifact, bundle, recording or fingerprint) and what was verified."""
    name: str           # base name, as the rerun commands use it
    kind: str
    sha256: str
    bytes: int
    label: str
    verified: str       # what was checked when it was read
    used: bool = True
    note: str = ""

    def as_dict(self):
        """The fields as a plain dict for the JSON report."""
        return dict(vars(self))


@dataclass
class OutputInfo:
    """One artifact output: its shape, dtype and the float64 bound statistics over every sample."""
    index: int
    name: str
    shape: List[int]
    dtype: str
    threshold: float     # relative L2 limit against the float64 expected output
    bound_max: float     # largest finite per element bound over every sample
    bound_median: float

    def as_dict(self):
        """The fields as a plain dict for the JSON report (non finite numbers as strings)."""
        d = dict(vars(self))
        for k in ("threshold", "bound_max", "bound_median"):
            d[k] = _num(d[k])
        return d


@dataclass
class Verdict:
    """The float64 verdict of one runtime on one output over every sample."""
    status: str          # ok, suspect, divergent (truestar check's labels)
    rel_err: float       # worst relative L2 error over the samples
    max_abs: float
    beyond: int          # elements beyond the per element bound, every sample
    total: int

    def as_dict(self):
        """The fields as a plain dict for the JSON report."""
        return {"status": self.status, "rel_err": _num(self.rel_err), "max_abs": _num(self.max_abs),
                "beyond": self.beyond, "total": self.total}


@dataclass
class Column:
    """One runtime on one machine run (one bundle)."""
    machine: str
    runtime: str
    source: str
    fingerprint: Dict[str, Any]
    recorded_status: str
    digests: List[str] = field(default_factory=list)       # per output
    verdicts: List[Verdict] = field(default_factory=list)  # per output
    comparable: bool = True

    @property
    def key(self) -> str:
        """`machine / runtime`, the column's name in every table."""
        return f"{self.machine} / {self.runtime}"

    @property
    def env_hash(self) -> str:
        """The sha256 of the bundle's whole fingerprint."""
        return _json_hash(self.fingerprint)

    @property
    def host(self) -> str:
        """A short hash of the hardware part of the fingerprint: equal for two runs on one host."""
        from ..recdiff.fingerprint import HARDWARE, kind

        hw = {k: v for k, v in self.fingerprint.items() if kind(k) == HARDWARE or k == "platform"}
        return _json_hash(hw)[:12]

    def as_dict(self):
        """The column as a plain dict for the JSON report."""
        return {"machine": self.machine, "runtime": self.runtime, "source": self.source,
                "fingerprint": self.fingerprint, "env_sha256": self.env_hash, "host": self.host,
                "recorded_status": self.recorded_status, "digests": self.digests,
                "verdicts": [v.as_dict() for v in self.verdicts], "comparable": self.comparable}


@dataclass
class EvidenceReport:
    """Everything the report shows, built by `build` and rendered by `write` (HTML) or `to_text`."""
    artifact: Dict[str, Any]
    inputs: List[InputFile]
    columns: List[Column]
    outputs: List[OutputInfo]
    same_bits: List[Dict[str, Any]]
    versions: List[Dict[str, Any]]
    version_columns: List[str]
    supporting: List[Dict[str, Any]]
    rerun: List[Dict[str, str]]
    issues: List[Tuple[str, str]]
    samples: int
    date: str
    signer: str = ""
    signer_title: str = ""
    org: str = ORG
    title: str = TITLE
    generator: Dict[str, Any] = field(default_factory=dict)

    @property
    def hosts(self) -> int:
        """How many distinct hosts the columns come from."""
        return len({c.host for c in self.columns})

    @property
    def machines(self) -> List[str]:
        """The machine labels in input order, each once."""
        out: List[str] = []
        for c in self.columns:
            if c.machine not in out:
                out.append(c.machine)
        return out

    @property
    def status(self) -> str:
        """`finding` when a finding code was raised or no column could be used, else `ok`."""
        return "finding" if any(c in FINDING_CODES for c, _ in self.issues) or not self.columns else "ok"

    def as_dict(self) -> Dict[str, Any]:
        """The whole report as a plain dict (the JSON written next to the HTML)."""
        return {"title": self.title, "org": self.org, "date": self.date, "signer": self.signer,
                "signer_title": self.signer_title, "status": self.status, "artifact": self.artifact,
                "samples": self.samples, "hosts": self.hosts, "machines": self.machines,
                "inputs": [i.as_dict() for i in self.inputs], "columns": [c.as_dict() for c in self.columns],
                "outputs": [o.as_dict() for o in self.outputs], "same_bits": self.same_bits,
                "versions": self.versions, "version_columns": self.version_columns,
                "supporting": self.supporting, "rerun": self.rerun,
                "codes": sorted({c for c, _ in self.issues}),
                "issues": [{"code": c, "message": m} for c, m in self.issues], "generator": self.generator}

    def to_text(self) -> str:
        """A short plain text summary: one line per column and per same bits row."""
        a = self.artifact
        lines = [f"truestar evidence: {a['name']} (sha256 {a['sha256'][:16]}), {len(self.machines)} machine "
                 f"run(s) on {self.hosts} distinct host(s), {len(self.columns)} runtime column(s), "
                 f"{self.samples} samples"]
        for c in self.columns:
            worst = max(c.verdicts, key=lambda v: v.rel_err) if c.verdicts else None
            st = "/".join(sorted({v.status.upper() for v in c.verdicts})) or "-"
            lines.append(f"  {c.key:<32} {st:<10} worst rel {worst.rel_err:.2g}" if worst else f"  {c.key}")
        for row in self.same_bits:
            same = {True: "same bits", False: "BITS DIFFER", None: "one run only"}[row["same"]]
            lines.append(f"  {row['runtime']:<16} output {row['output']}: {same} across {len(row['cells'])} run(s)")
        for c, m in self.issues:
            lines.append(f"  [{c}] {m}")
        lines.append(f"status: {self.status}")
        return "\n".join(lines)


# ----------------------------------------------------------------------------- readers


def _detect(path: str) -> str:
    low = path.lower()
    if low.endswith(".tsgold"):
        return BUNDLE
    if low.endswith(".tsrec"):
        return RECORDING
    if low.endswith(".json"):
        return FINGERPRINT
    if zipfile.is_zipfile(path):
        try:
            with zipfile.ZipFile(path) as z:
                if "manifest.json" in z.namelist():
                    return BUNDLE
        except zipfile.BadZipFile:
            pass
    with open(path, "rb") as f:
        head = f.read(64)
    if head.lstrip().startswith(b"{"):
        return FINGERPRINT
    return RECORDING


def _artifact(path: str) -> Tuple[Dict[str, Any], InputFile]:
    from ..conform import artifact as A

    if not os.path.isfile(path):
        raise EvidenceError("TS710", f"{path} not found")
    try:
        fmt = A.detect(path)
    except Exception as exc:
        raise EvidenceError("TS710", f"{path}: {exc}") from exc
    if fmt != A.TSTAR:
        raise EvidenceError("TS710", f"{path} is a {fmt} file; the evidence report certifies a Truestar .tstar "
                                     "artifact on the Truestar runtime (export with `truestar export`)")
    try:
        art = A.load(path)
    except Exception as exc:
        raise EvidenceError("TS710", str(exc)) from exc
    sha, n = file_sha256(path)
    r = art.runner
    ev = r.evidence or {}
    info = {"name": os.path.basename(path), "sha256": sha, "bytes": n, "format": "tstar",
            "nodes": art.node_count(), "signature": r.signature(),
            "inputs": [{"name": nm, "shape": list(sh), "dtype": np.dtype(dt).name} for nm, sh, dt in art.input_specs()],
            "outputs": art.output_names(),
            "export": {k: ev.get(k) for k in ("model", "model_class", "program_hash", "truestar_version",
                                              "torch_version", "python_version", "created_utc", "verified",
                                              "tolerance", "reference") if k in ev}}
    f = InputFile(info["name"], ARTIFACT, sha, n, "artifact",
                  "read as a Truestar artifact (format and version checked by the loader)")
    return info, f


def _bundle_columns(b, label: str, name: str, outputs: List[OutputInfo]) -> List[Column]:
    from ..compare import OK, worst
    from ..conform.core import _rel

    m = b.manifest
    samples = m["samples"]
    expected = [b.expected(k) for k in range(samples)]
    bounds = [[b.array(f"bound/s{k}_{o['index']}.npy") for o in m["outputs"]] for k in range(samples)]
    cols = []
    for rt in sorted(m.get("runtimes", {})):
        rec = m["runtimes"][rt]
        col = Column(label, rt, name, dict(rec.get("fingerprint") or {}), rec.get("status", ""))
        per_sample = [b.runtime_outputs(rt, k) for k in range(samples)]
        if any(p is None for p in per_sample):
            continue
        for j, o in enumerate(outputs):
            got = [per_sample[k][j] for k in range(samples)]
            col.digests.append(_arrays_digest(got))
            st, rel, mx, beyond, total = OK, 0.0, 0.0, 0, 0
            for k in range(samples):
                exp = expected[k][j]
                d = _rel(got[k], exp)
                st = worst(st, d.status(o.threshold))
                rel, mx = max(rel, d.rel_err), max(mx, d.max_abs)
                if np.shape(got[k]) == np.shape(exp):
                    a = np.asarray(got[k], np.float64)
                    fin = np.isfinite(exp) & np.isfinite(a)
                    beyond += int((np.abs(a - exp)[fin] > bounds[k][j][fin]).sum())
                total += int(np.size(exp))
            col.verdicts.append(Verdict(st, rel, mx, beyond, total))
        cols.append(col)
    return cols


def _outputs_of(b) -> List[OutputInfo]:
    m = b.manifest
    out = []
    for o in m["outputs"]:
        bs = [b.array(f"bound/s{k}_{o['index']}.npy") for k in range(m["samples"])]
        flat = np.concatenate([np.asarray(x, np.float64).ravel() for x in bs]) if bs else np.zeros(0)
        fin = flat[np.isfinite(flat)]
        out.append(OutputInfo(o["index"], o.get("name", str(o["index"])), list(o["shape"]), o.get("dtype", ""),
                              float(o["threshold"]), float(fin.max()) if fin.size else float("inf"),
                              float(np.median(fin)) if fin.size else float("inf")))
    return out


def _inputs_key(m: Dict[str, Any]) -> str:
    """Hash of the bundle's inputs (by their stored sha256) and output signature."""
    files = [f for sample in m["inputs"] for f in sample]
    return _json_hash({"inputs": [m["sha256"].get(f) for f in files], "samples": m["samples"],
                       "outputs": [(o["index"], list(o["shape"])) for o in m["outputs"]]})


def _recording(path: str, label: str, name: str) -> Dict[str, Any]:
    from ..recdiff.record import load as load_recording
    from ..recdiff import store as S

    try:
        rec = load_recording(path)
    except S.RecordError as exc:
        raise EvidenceError("TS065", f"{name}: {exc}") from exc
    h = rec.header
    plain = [rec.tensor(i).numpy() for i in h.get("plain_out", [])]
    return {"label": label, "file": name, "kind": RECORDING,
            "model": h["model"].get("name"), "model_class": h["model"].get("class"),
            "dtype": h["model"].get("dtype"), "device": h.get("device"), "mode": h.get("mode"),
            "module_calls": len(rec.calls), "truestar_version": h.get("truestar_version"),
            "output_sha256": _arrays_digest(plain), "env": rec.env}


def _fingerprint_file(path: str, label: str, name: str) -> Dict[str, Any]:
    try:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
    except Exception as exc:
        raise EvidenceError("TS710", f"{name}: not JSON ({type(exc).__name__}: {exc})") from exc
    if not str(doc.get("schema", "")).startswith("truestar.fingerprint/"):
        raise EvidenceError("TS710", f"{name}: not a truestar fingerprint file (schema {doc.get('schema')!r})")
    env = doc.get("env") or {}
    rows = doc.get("rows") or doc.get("results") or []
    return {"label": label, "file": name, "kind": FINGERPRINT, "schema": doc.get("schema"),
            "rows": len(rows) if isinstance(rows, list) else None,
            "gpu": env.get("gpu"), "cpu": env.get("cpu"), "env": env}


# ----------------------------------------------------------------------------- versions

# display names for version keys; anything else shows its key
_NAMES = {"python": "Python", "numpy": "numpy", "driver": "GPU driver (firmware)", "torch": "PyTorch",
          "torch.git": "PyTorch git hash", "cuda.runtime": "CUDA runtime", "cudnn": "cuDNN",
          "triton": "Triton", "hip": "HIP", "truestar": "Truestar", "torch.cuda": "CUDA runtime",
          "cuda_runtime": "CUDA runtime", "torchvision": "torchvision", "git": "Truestar git commit"}


def _component(key: str) -> str:
    k = key[len("runtime."):] if key.startswith("runtime.") else key
    return _NAMES.get(k, k)


def _versions(columns: List[Column], artifact: Dict[str, Any], supporting: List[Dict[str, Any]],
              generator: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[str]]:
    from ..recdiff.fingerprint import VERSION, kind

    cols: List[Tuple[str, Dict[str, Any]]] = []
    ex = artifact.get("export", {})
    cols.append(("export of the artifact", {"Truestar": ex.get("truestar_version"), "PyTorch": ex.get("torch_version"),
                                            "Python": ex.get("python_version")}))
    for c in columns:
        vals = {}
        for k, v in c.fingerprint.items():
            if kind(k) == VERSION and k != "runtime.name" and v is not None:
                vals[_component(k)] = v
        cols.append((c.key, vals))
    for s in supporting:
        vals = {}
        env = s.get("env") or {}
        for k, v in env.items():
            if s["kind"] == RECORDING and kind(k) != VERSION:
                continue
            if s["kind"] == FINGERPRINT and k not in ("truestar", "git", "python", "torch", "numpy", "cuda_runtime",
                                                      "cudnn", "driver", "triton", "torchvision"):
                continue
            if v is not None:
                vals[_component(k)] = v
        cols.append((f"{s['label']} ({s['kind']}, context)", vals))
    cols.append(("report generator", {"Truestar": generator.get("truestar"), "Python": generator.get("python"),
                                      "numpy": generator.get("numpy")}))
    # one column per distinct version set: runs that recorded the same versions share a column
    merged: List[Tuple[str, Dict[str, str]]] = []
    for label, vals in cols:
        clean = {n: _clean(n, v) for n, v in vals.items() if v is not None}
        for i, (lab, other) in enumerate(merged):
            if other == clean and not label.startswith(("export", "report")) and not lab.startswith(("export", "report")):
                merged[i] = (f"{lab}; {label}", other)
                break
        else:
            merged.append((label, clean))
    order = ["Truestar", "PyTorch", "CUDA runtime", "Triton", "cuDNN", "HIP", "GPU driver (firmware)", "Python", "numpy"]
    names = sorted({n for _, v in merged for n in v}, key=lambda n: (order.index(n) if n in order else len(order), n))
    rows = [{"component": n, "values": {label: v.get(n) for label, v in merged}} for n in names]
    return rows, [label for label, _ in merged]


def _clean(name: str, value: Any) -> str:
    """'numpy 2.2.6' under the numpy row reads as 2.2.6."""
    s = str(value)
    return s[len(name) + 1:] if s.lower().startswith(name.lower() + " ") else s


# ----------------------------------------------------------------------------- build


def _q(name: str) -> str:
    return name if re.fullmatch(r"[\w.:/\+=@-]+", name) else '"' + name.replace('"', '\\"') + '"'


def build(artifact: str, evidence: Sequence[str], *, labels: Optional[Sequence[str]] = None,
          date: Optional[str] = None, signer: str = "", signer_title: str = "",
          title: str = TITLE, org: str = ORG) -> EvidenceReport:
    """Read the artifact and every evidence file and return the report (no model runs here).

    labels: one name per evidence file, in order (default: the file name without extension).
    date: YYYY-MM-DD for the signature block (default today).
    Raises EvidenceError when a file is missing, damaged or not an artifact or evidence file."""
    from .. import __version__
    from ..conform.golden import Bundle, GoldenError

    if not evidence:
        raise EvidenceError("TS710", "give at least one conform bundle (.tsgold) next to the artifact")
    date = date or datetime.date.today().isoformat()
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
        raise EvidenceError("TS710", f"date {date!r} is not YYYY-MM-DD")
    if labels is not None and len(labels) != len(evidence):
        raise EvidenceError("TS710", f"{len(labels)} labels for {len(evidence)} evidence files; give one per file")
    art, art_file = _artifact(artifact)
    files: List[InputFile] = [art_file]
    issues: List[Tuple[str, str]] = []
    columns: List[Column] = []
    supporting: List[Dict[str, Any]] = []
    outputs: List[OutputInfo] = []
    ref_key: Optional[str] = None
    samples = 0
    rerun: List[Dict[str, str]] = []
    seen: Dict[str, int] = {}
    used_labels: List[str] = []
    for i, path in enumerate(evidence):
        if not os.path.isfile(path):
            raise EvidenceError("TS710", f"{path} not found")
        name = os.path.basename(path)
        label = labels[i] if labels else os.path.splitext(name)[0]
        if label in seen:
            seen[label] += 1
            label = f"{label} ({seen[label]})"
        else:
            seen[label] = 1
        used_labels.append(label)
        sha, n = file_sha256(path)
        kind = _detect(path)
        if kind == BUNDLE:
            try:
                b = Bundle(path)
            except GoldenError as exc:
                raise EvidenceError("TS632", str(exc)) from exc
            m = b.manifest
            f = InputFile(name, BUNDLE, sha, n, label,
                          f"every file inside matched its sha256 in the bundle manifest ({len(m['sha256'])} files)")
            files.append(f)
            if m["artifact"]["sha256"] != art["sha256"]:
                f.used, f.note = False, "written for another artifact"
                issues.append(("TS711", f"{name} was written for {m['artifact']['name']} (sha256 "
                                        f"{m['artifact']['sha256'][:16]}), not {art['name']} (sha256 "
                                        f"{art['sha256'][:16]}); it is left out of every table"))
                continue
            key = _inputs_key(m)
            if ref_key is None:
                ref_key, outputs, samples = key, _outputs_of(b), m["samples"]
            cols = _bundle_columns(b, label, name, outputs if key == ref_key else _outputs_of(b))
            if key != ref_key:
                f.note = "other inputs than the first bundle"
                for c in cols:
                    c.comparable = False
                issues.append(("TS712", f"{name} holds other inputs or outputs than the first bundle, so its "
                                        "bits are not compared; its float64 verdicts are still shown"))
            columns += cols
            rts = ",".join(c.runtime for c in cols)
            rerun.append({"label": label, "command": f"truestar conform replay {_q(name)} {_q(art['name'])}"
                                                     + (f" --runtimes {rts}" if rts else "")})
        elif kind == RECORDING:
            s = _recording(path, label, name)
            files.append(InputFile(name, RECORDING, sha, n, label,
                                   "file sha256 trailer matched; header and tensor blobs decoded"))
            supporting.append(s)
        else:
            s = _fingerprint_file(path, label, name)
            files.append(InputFile(name, FINGERPRINT, sha, n, label, "parsed as truestar.fingerprint JSON"))
            supporting.append(s)
    if not columns:
        issues.append(("TS710", "no conform bundle for this artifact was given, so nothing is certified"))
    for c in columns:
        for o, v in zip(outputs if c.comparable else [None] * len(c.verdicts), c.verdicts):
            name = f"output {o.name}" if o else "an output"
            if v.status == "divergent":
                issues.append(("TS714", f"{c.key}: {name} is DIVERGENT from float64 (relative error {v.rel_err:.3g})"))
            elif v.status == "suspect":
                issues.append(("TS715", f"{c.key}: {name} is SUSPECT against float64 (relative error {v.rel_err:.3g})"))
    same_bits = []
    comparable = [c for c in columns if c.comparable]
    for rt in sorted({c.runtime for c in comparable}):
        group = [c for c in comparable if c.runtime == rt]
        for j, o in enumerate(outputs):
            cells = {c.machine: c.digests[j] for c in group if j < len(c.digests)}
            same = None if len(cells) < 2 else len(set(cells.values())) == 1
            same_bits.append({"runtime": rt, "output": o.name, "cells": cells, "same": same,
                              "hosts": len({c.host for c in group})})
            if same is False:
                diff = sorted(m for m, d in cells.items() if d != next(iter(cells.values())))
                issues.append(("TS713", f"{rt}, output {o.name}: the bits differ between runs "
                                        f"({', '.join(diff)} against {next(iter(cells))})"))
    hosts = len({c.host for c in columns})
    if columns and hosts < 2:
        issues.append(("TS716", "every bundle comes from one host, so the same bits table shows run to run "
                                "repeatability on that host, not agreement across chips"))
    import platform

    generator = {"truestar": __version__, "python": platform.python_version(), "numpy": np.__version__}
    versions, version_columns = _versions(columns, art, supporting, generator)
    regen = ["truestar evidence", _q(art["name"])] + [_q(f.name) for f in files[1:]]
    for lab in labels or []:
        regen.append("--label " + _q(lab))
    regen.append(f"--date {date}")
    if signer:
        regen.append(f"--signer {_q(signer)}")
    if signer_title:
        regen.append(f"--signer-title {_q(signer_title)}")
    regen.append("-o evidence.html")
    rerun.append({"label": "rebuild this report", "command": " ".join(regen)})
    return EvidenceReport(artifact=art, inputs=files, columns=columns, outputs=outputs, same_bits=same_bits,
                          versions=versions, version_columns=version_columns, supporting=supporting,
                          rerun=rerun, issues=issues, samples=samples, date=date, signer=signer,
                          signer_title=signer_title, org=org, title=title, generator=generator)
