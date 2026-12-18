"""Agent output: compact, stable, versioned JSON for AI coding agents (`--format agent`).

The schema is documented in docs/AGENT_INTERFACE.md. Rules that keep it safe to act on:

* `schema_version` changes only when a field is removed or changes meaning. Adding fields does not
  bump it, so agents must ignore unknown fields.
* Strict JSON: no NaN or Infinity. A number that is not finite or was not measured is null, and the
  `nonfinite_mismatch` / `shape_mismatch` flags say why.
* Every finding carries a stable code from truestar.codes.
"""

from __future__ import annotations

import inspect
import json
import math
import os
import re
import sys
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from .codes import CODES, INFO, Issue, fix, severity, slug

if TYPE_CHECKING:
    from torch import nn

    from .check import BackendResult, CheckReport

# This module does not import torch, so error documents (and the MCP server) stay light.
OK = "ok"  # truestar.compare.OK


def _torch_version() -> str:
    t = sys.modules.get("torch")
    if t is not None:
        return t.__version__
    try:
        from importlib.metadata import version

        return version("torch")
    except Exception:
        return "unknown"

SCHEMA_VERSION = 1
EXIT_OK, EXIT_DIVERGENT, EXIT_USAGE = 0, 1, 2
MAX_MODULES = 5  # modules_over_threshold is capped so the output stays small


# ----------------------------------------------------------------------------- paths in output


def display_path(path: str) -> str:
    """A path as the check output shows it: relative to the working directory when the file is inside
    it (receipts read the same on every machine), else absolute. ``TRUESTAR_PATHS=absolute`` keeps
    every path absolute (the MCP server sets it: its child processes run in another directory).

    Args:
        path: a file or directory path.
    """
    full = os.path.abspath(path)
    if os.environ.get("TRUESTAR_PATHS", "relative") == "absolute":
        return full
    try:
        rel = os.path.relpath(full)
    except ValueError:  # another drive on Windows
        return full
    return full if rel == os.pardir or rel.startswith(os.pardir + os.sep) else rel


def _shown(src: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """A source location dict with its file as display_path shows it."""
    if src is None or not src.get("file"):
        return src
    return dict(src, file=display_path(src["file"]))


# ----------------------------------------------------------------------------- source lookup


def _library_roots() -> List[str]:
    roots = []
    for mod in ("torch", "torchvision", "torchaudio", "transformers", "timm"):
        m = sys.modules.get(mod)
        f = getattr(m, "__file__", None) if m is not None else None
        if f:
            roots.append(os.path.dirname(os.path.abspath(f)))
    roots.append(os.path.dirname(os.path.abspath(__file__)))  # truestar itself
    return [os.path.normcase(r) for r in roots]


def _is_library(path: str) -> bool:
    p = os.path.normcase(os.path.abspath(path))
    if any(p.startswith(r + os.sep) for r in _library_roots()):
        return True
    parts = p.replace("\\", "/").split("/")
    return "site-packages" in parts or "dist-packages" in parts


def class_source(cls: type) -> Optional[Dict[str, Any]]:
    """File and first line of a class definition, or None when Python cannot tell."""
    try:
        path = inspect.getsourcefile(cls)
        if path is None:
            return None
        _, line = inspect.getsourcelines(cls)
    except (TypeError, OSError):
        return None
    return {
        "file": os.path.abspath(path),
        "line": int(line),
        "qualname": f"{cls.__module__}.{cls.__qualname__}",
        "user_code": not _is_library(path),
    }


def module_source(model: "nn.Module", name: str) -> Dict[str, Any]:
    """Source location for the module at `name` inside `model`.

    `module` is where the module's own class is defined. `user` is the nearest module, itself or an
    ancestor, whose class is defined outside torch and other installed libraries: that is the code
    the user can edit (for a blamed nn.Linear inside a user's MLP it points at the MLP class).
    """
    from .capture import ROOT

    chain = [ROOT] if name == ROOT else [ROOT] + [
        ".".join(name.split(".")[: i + 1]) for i in range(len(name.split(".")))
    ]
    mods = [(n, model if n == ROOT else model.get_submodule(n)) for n in chain]
    own = class_source(type(mods[-1][1]))
    user = None
    for n, m in reversed(mods):
        src = class_source(type(m))
        if src is not None and src["user_code"]:
            user = dict(src, module=n)
            break
    return {"module": own, "user": user}


# ----------------------------------------------------------------------------- helpers


def _num(x: Optional[float]) -> Optional[float]:
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def exit_code_for(status: str) -> int:
    """The exit code of a check status: 0 for ok, else 1.

    Args:
        status: the status.
    """
    return EXIT_OK if status == OK else EXIT_DIVERGENT


def _repro_info(path: Optional[str], device: str) -> Optional[Dict[str, str]]:
    if not path:
        return None
    return {
        "path": display_path(path),
        "command": f'"{sys.executable}" "{display_path(path)}"',
        "control_command": f'"{sys.executable}" "{display_path(path)}" cpu',
        "device": device,
    }


_LOSES_DIGITS = re.compile(r"op drilldown on (?P<module>\S+): .*the formula loses its digits at "
                           r"(?P<op>\S+) \(op (?P<index>\d+) of (?P<total>\d+), amplification "
                           r"(?P<amp>[0-9.eE+-]+)\)")
_OTHER_OPS = re.compile(r"op drilldown on (?P<module>\S+): .*the module runs different ops on this backend")


def diagnosis(notes: List[str]) -> List[Dict[str, Any]]:
    """The conclusions of the op drilldown, from the notes the text report prints, as data.

    ``ill_conditioned_formula``: no op is wrong for its own inputs; the module's math loses its
    digits at ``op`` (``amplification``: how much the exact float64 op magnifies one rounding).
    ``different_ops``: the module runs other ops on this backend than in the reference.
    """
    out: List[Dict[str, Any]] = []
    for n in notes:
        m = _LOSES_DIGITS.search(n)
        if m:
            out.append({"kind": "ill_conditioned_formula", "module": m["module"], "op": m["op"],
                        "op_index": int(m["index"]), "op_total": int(m["total"]),
                        "amplification": _num(float(m["amp"])), "note": n})
            continue
        m = _OTHER_OPS.search(n)
        if m:
            out.append({"kind": "different_ops", "module": m["module"], "note": n})
    return out


def _backend(r: "BackendResult") -> Dict[str, Any]:
    from .compare import LOCAL_FACTOR

    fd = r.first_divergent
    blamed = None
    if fd is not None:
        iso = fd.isolated
        rel = _num(iso.rel_err) if iso is not None else None
        src = r.blame_source or {}
        blamed = {
            "key": fd.key,
            "name": fd.name,
            "type": fd.type_name,
            "leaf": fd.is_leaf,
            "own_code": not fd.is_leaf,  # True: the error is in this module's own forward code
            "status": fd.status,
            "rel_err": rel,
            "threshold": fd.threshold,
            "ratio": None if rel is None else rel / fd.threshold,
            "local_err": _num(iso.local_err) if iso is not None else None,
            "local_limit": None if fd.threshold is None else fd.threshold * LOCAL_FACTOR,
            "local_at": (iso.local_at or None) if iso is not None else None,
            "localized": (iso is not None and fd.threshold is not None
                          and bool(iso.localized(fd.threshold))),
            "nonfinite_mismatch": bool(iso.nonfinite_mismatch) if iso is not None else False,
            "shape_mismatch": bool(iso.shape_mismatch) if iso is not None else False,
            "error": fd.error or None,
            "source": _shown(src.get("module")),
            "user_source": _shown(src.get("user")),
        }
    over = [l for l in r.layers if l.status != OK]
    output = None
    if r.output is not None:
        output = {
            "rel_err": _num(r.output.rel_err),
            "max_abs": _num(r.output.max_abs),
            "nonfinite_mismatch": bool(r.output.nonfinite_mismatch),
            "shape_mismatch": bool(r.output.shape_mismatch),
            "local_err": _num(r.output.local_err),
            "local_at": r.output.local_at or None,
        }
    return {
        "name": r.backend.name,
        "device": r.backend.device,
        "description": r.backend.description,
        "status": r.status,
        "codes": r.codes,
        "output": output,
        "decisions": {"total": r.decisions, "flips": r.flips, "near_tie_flips": r.tie_flips},
        "blamed_module": blamed,
        "modules_checked": len([l for l in r.layers if l.replayed]),
        "modules_over_threshold_count": len(over),
        "modules_over_threshold": [
            {
                "key": l.key,
                "type": l.type_name,
                "status": l.status,
                "rel_err": _num(l.isolated.rel_err) if l.isolated is not None else None,
                "local_err": _num(l.isolated.local_err) if l.isolated is not None else None,
                "accumulated_rel_err": _num(l.propagated.rel_err) if l.propagated else None,
                "threshold": l.threshold,
            }
            for l in over[:MAX_MODULES]
        ],
        "blamed_op": _op(r),
        "repro": _repro_info(r.repro_path, r.backend.device),
        "op_repro": _repro_info(getattr(r, "op_repro_path", None), r.backend.device),
        "error": r.error or None,
        "stack": _stack(r),
        "precision": r.precision,
        "notes": list(r.notes),
        "diagnosis": diagnosis(r.notes),
    }


def _stack(r: "BackendResult") -> Optional[Dict[str, Any]]:
    """Compiler or runtime backends: how the engine was checked and localized (JSON safe)."""
    s = getattr(r, "stack", None)
    if not s:
        return None
    return {k: v for k, v in s.items() if not callable(v)}


def _op(r: "BackendResult") -> Optional[Dict[str, Any]]:
    """The exact ATen op inside the blamed module, when op drilldown found one."""
    op = getattr(r, "first_divergent_op", None)
    if op is None:
        return None
    rel = _num(op.isolated.rel_err) if op.isolated is not None else None
    return {
        "op": op.op,
        "module": op.module,
        "index": op.index,
        "total": op.total,
        "inputs": [{"dtype": d, "shape": list(sh)} for d, sh in zip(op.input_dtypes, op.input_shapes)],
        "rel_err": rel,
        "threshold": op.threshold,
        "ratio": None if rel is None else rel / op.threshold,
        "runs_in_reference": bool(op.matched),
        "kernel": getattr(op, "kernel", None),
    }


def next_actions(report: "CheckReport", model_file: Optional[str] = None) -> List[Dict[str, Any]]:
    """Short, ordered list of what an agent should do next. Empty when everything matches."""
    acts: List[Dict[str, Any]] = []
    torch_pin = f"torch=={_torch_version().split('+')[0]}"

    def add(kind: str, description: str, command: Optional[str] = None, **extra):
        a = {"kind": kind, "description": description, "command": command}
        a.update(extra)
        acts.append(a)

    if any(i.code == "TS003" for i in report.issues):
        add("note_reference_degraded",
            "The float64 reference could not run, so CPU results are not checked. Find the op with "
            "no float64 kernel if CPU correctness matters.")
    for r in report.results:
        if r.status == OK:
            continue
        b = r.backend.name
        if r.error:
            add("inspect_failure",
                f"The model raised on {b}: {r.error}. Fix or report that error first; nothing "
                "else on this backend was checked.", backend=b)
            continue
        fd = r.first_divergent
        repro = _repro_info(r.repro_path, r.backend.device)
        op_repro = _repro_info(getattr(r, "op_repro_path", None), r.backend.device)
        if op_repro:
            op = r.first_divergent_op
            what = "ONNX node" if r.backend.kind == "webgpu" else "PyTorch op"
            add("confirm_op_repro",
                f"Run the single op repro for {op.op} on {b}; exit code 1 shows this one {what} "
                "is wrong on its own. This is the smallest possible bug report.",
                op_repro["command"], backend=b, op=op.op)
        if repro:
            add("confirm_repro",
                f"Run the repro on {b}; exit code 1 confirms the divergence on its own.",
                repro["command"], backend=b)
            add("control_repro",
                "Run the same repro on CPU; exit code 0 shows the module itself is fine and the "
                f"{b} kernel is at fault.", repro["control_command"], backend=b)
        if fd is not None:
            src = r.blame_source or {}
            own, user = src.get("module"), src.get("user")
            ill = [d for d in diagnosis(r.notes) if d["kind"] == "ill_conditioned_formula"]
            if own is not None and own["user_code"] and ill:
                d = ill[0]
                add("rewrite_formula",
                    f"No kernel is wrong: the math in your class {own['qualname']} ({fd.key}) loses its "
                    f"digits at {d['op']} (op {d['op_index']} of {d['op_total']}, amplification "
                    f"{d['amplification']:.1e}), so float32 cannot carry it on {b}. Rewrite that step in "
                    "a numerically stable form (for example subtract the mean before squaring instead "
                    "of E[x*x] - E[x]**2), or compute it in float64, then rerun the check.",
                    _rerun(model_file), file=display_path(own["file"]), line=own["line"], backend=b,
                    op=d["op"], code="TS010")
            elif own is not None and own["user_code"]:
                add("inspect_source",
                    f"The blamed module {fd.key} is your class {own['qualname']}. Check its forward "
                    f"for code that behaves differently on {b}.",
                    file=display_path(own["file"]), line=own["line"], backend=b)
            elif r.backend.kind == "webgpu":
                if user is not None:
                    add("inspect_source",
                        f"The blamed module {fd.key} ({fd.type_name}) is used inside your class "
                        f"{user['qualname']}.", file=display_path(user["file"]), line=user["line"], backend=b)
                _webgpu_actions(add, r, b, repro, op_repro)
            elif own is not None and own["qualname"].startswith("truestar.testing."):
                add("injected_fault",
                    f"The blamed module {fd.key} is a truestar.testing fault injector "
                    f"({fd.type_name}): this divergence was put there on purpose.", backend=b)
            else:
                owner = own["qualname"].split(".")[0] if own is not None else "unknown"
                if user is not None:
                    add("inspect_source",
                        f"The blamed module {fd.key} ({fd.type_name}) is a library class; it is "
                        f"used inside your class {user['qualname']}.",
                        file=display_path(user["file"]), line=user["line"], backend=b)
                add("pin_torch",
                    f"The divergence is inside a library module ({fd.type_name}) on {b} with "
                    f"{torch_pin}. Run the repro under another torch release and pin one that "
                    "passes, or move this module to a backend that passes.",
                    current=torch_pin, backend=b)
                if repro:
                    add("report_upstream",
                        f"Report to PyTorch"
                        + ("" if owner == "torch" else f" (or {owner}, which defines "
                           f"{fd.type_name}, if its code branches on device)")
                        + f" with the repro folder {os.path.dirname(repro['path'])} "
                        + ("(op_repro.py is the smallest report, plus repro.py and payloads), "
                           if op_repro else "(repro.py plus payload.pt), ")
                        + f"{torch_pin} and the {b} device description.",
                        backend=b, repro_dir=os.path.dirname(repro["path"]))
        codes = r.codes
        if "TS012" in codes:
            add("wrap_in_module",
                "The output diverges but no module is to blame: move the code between modules "
                "into an nn.Module and rerun to locate it.", backend=b)
        if "TS004" in codes:
            add("check_control_flow",
                f"Different modules ran on {b} than on the reference: look for branches on device, "
                "shape or data.", backend=b)
        if "TS013" in codes:
            add("check_flips",
                f"{r.flips - r.tie_flips} predictions changed on {b}. Treat the backend as "
                "not safe for this model until the blamed module is fixed.", backend=b)
    return acts


def _rerun(model_file: Optional[str]) -> Optional[str]:
    """The command that reruns this check, when the model file is known."""
    path = display_path(model_file) if model_file else None
    return f'truestar check "{path}" --format agent' if path else None


def _webgpu_actions(add, r, b, repro, op_repro) -> None:
    """Remedies for a WebGPU finding: the runtime is ONNX Runtime's WebGPU EP, not torch."""
    op = r.first_divergent_op
    opts = r.backend.options or {}
    low = op is not None and any("float16" in d for d in op.input_dtypes)
    if (low and any(k in op.op for k in ("MatMul", "Gemm"))
            and opts.get("enableMatmulFp32Accumulation") != "1"):
        add("try_ep_option",
            f"Rerun with --backends \"{b}+enableMatmulFp32Accumulation=1\": ONNX Runtime's WebGPU "
            "EP accumulates some float16 MatMul shapes in float16 by default (docs/WEBGPU.md). "
            "If the rerun is clean, set that EP option where the model is deployed.",
            backend=b, ep_option="enableMatmulFp32Accumulation=1")
    if repro:
        info = r.backend.info or {}
        add("report_upstream",
            "Report to ONNX Runtime (WebGPU EP) with the repro folder "
            f"{os.path.dirname(repro['path'])} ("
            + ("op_repro.py is the smallest report, " if op_repro else "")
            + f"repro.py, the .onnx files and inputs), onnxruntime {info.get('onnxruntime', '?')}, "
            f"onnxruntime-ep-webgpu {info.get('ep_version', '?')} and the adapter: "
            f"{r.backend.description}.", backend=b, repro_dir=os.path.dirname(repro["path"]))


# ----------------------------------------------------------------------------- documents


def _envelope(status: str, exit_code: int) -> Dict[str, Any]:
    from . import __version__

    return {
        "schema_version": SCHEMA_VERSION,
        "tool": "truestar",
        "command": "check",
        "truestar_version": __version__,
        "torch_version": _torch_version(),
        "status": status,
        "exit_code": exit_code,
    }


def report_to_agent(report: "CheckReport", model_file: Optional[str] = None) -> Dict[str, Any]:
    """A check report as the agent JSON document (docs/AGENT_INTERFACE.md).

    Args:
        report: the ``CheckReport``.
        model_file: the model file, shown by display_path (relative inside the working directory).

    Returns:
        The document.
    """
    doc = _envelope(report.status, exit_code_for(report.status))
    doc.update({
        "model": {
            "name": report.model_name,
            "file": display_path(model_file) if model_file else None,
            "dtype": str(report.dtype).replace("torch.", ""),
        },
        "reference": report.reference,
        "codes": report.codes,
        "issues": [i.as_dict() for i in report.all_issues],
        "backends": [_backend(r) for r in report.results],
        "skipped": [
            {"name": n, "reason": why, "code": "TS001", "severity": INFO} for n, why in report.skipped
        ],
        "next_actions": next_actions(report, model_file),
    })
    return doc


def exception_code(exc: BaseException, default: str = "TS021"):
    """(code, message) for an exception caught at the top of a command.

    An exception that carries its own TS code (``MissingDependencyError`` is TS022,
    ``ModelFileError`` TS020) keeps it, with the code's own prefix taken off the message, so a
    missing numba reads ``error [TS022]: ... Install it with: pip install "truestar[cpu-kernels]"``
    rather than a TS021 wrapped around it. Anything else is ``default`` with the exception's type.
    """
    import re

    code = getattr(exc, "code", None)
    if isinstance(code, str) and re.fullmatch(r"TS\d+", code) and code in CODES:
        msg = str(exc)
        for pre in (f"{code} {slug(code)}: ", f"[{code}] ", f"{code}: "):
            if msg.startswith(pre):
                msg = msg[len(pre):]
                break
        return code, msg
    return default, f"{type(exc).__name__}: {exc}"


def error_to_agent(code: str, message: str, model_file: Optional[str] = None,
                   **extra: Any) -> Dict[str, Any]:
    """Agent document for a run that could not produce a report (exit code 2); its ``error`` field is the
    agent error contract v2 object of the failure (docs/ERROR_CONTRACT.md)."""
    doc = _envelope("error", EXIT_USAGE)
    issue = Issue(code, message).as_dict()
    actions = []
    if code == "TS001":
        avail = ",".join(extra.get("available") or ["cpu"])
        target = f'"{display_path(model_file)}"' if model_file else "<model.py>"
        actions.append({"kind": "use_available_backends",
                        "description": "Rerun with backends that exist here (listed in "
                                       "`available`).",
                        "command": f"truestar check {target} --backends {avail} --format agent"})
    elif code == "TS020":
        actions.append(_model_file_action(message, model_file))
    doc.update({
        "model": {"name": None, "file": display_path(model_file) if model_file else None,
                  "dtype": None},
        "reference": None,
        "codes": [code],
        "issues": [issue],
        "backends": [],
        "skipped": [],
        "next_actions": actions,
    })
    try:  # the agent error contract v2 object of the same failure (docs/ERROR_CONTRACT.md)
        from .errcontract import build

        doc["error"] = build(code, message)
    except KeyError:
        doc["error"] = None
    doc.update(extra)
    return doc


def _model_file_action(message: str, model_file: Optional[str]) -> Dict[str, Any]:
    """The next action for TS020, by its cause (the messages of truestar.cli._load)."""
    path = model_file or "the model file"
    if message.endswith(" not found"):
        return {"kind": "fix_path", "command": None,
                "description": f"{path} does not exist (relative paths are read from {os.getcwd()}). "
                               "Pass the path of an existing Python file."}
    if message.startswith("importing "):
        return {"kind": "fix_import", "command": f'python "{path}"',
                "description": f"Importing {path} raised (see the message). Fix that error; running "
                               "the file with python shows the full traceback."}
    if message.startswith("calling ") or message.startswith("building "):
        return {"kind": "fix_model_build", "command": None,
                "description": "get_model() or get_inputs() raised (see the message). Fix that "
                               "function so it returns an nn.Module and a tensor or tuple."}
    return {"kind": "fix_model_file", "command": None,
            "description": "The model file must define get_model() returning an nn.Module and "
                           "get_inputs() returning a tensor or tuple (examples/check_model.py)."}


def add_timing(doc: Dict[str, Any], t0: float, stages: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    """Add the wall clock facts to an agent document under ``timing`` (elapsed_s since ``t0``, a
    time.perf_counter value, and optional seconds per stage), so an agent can budget its next call.
    ``timing`` is the one key that changes from run to run: anything that hashes or compares documents
    leaves it out (the PR receipt holds it outside its sha256).

    Args:
        doc: the document (changed in place).
        t0: time.perf_counter() when the command started.
        stages: seconds per stage, or None.

    Returns:
        ``doc``.
    """
    import time

    doc["timing"] = {"elapsed_s": round(time.perf_counter() - t0, 3)}
    if stages:
        doc["timing"]["stages"] = {k: round(float(v), 3) for k, v in stages.items()}
    return doc


def dumps(doc: Dict[str, Any]) -> str:
    """Strict JSON (raises on NaN or Infinity so a broken document is never emitted)."""
    return json.dumps(doc, indent=2, allow_nan=False, sort_keys=False)


def _code_number(code: str) -> int:
    """TS1060 sorts after TS886: codes compare by number, not as text (four digit codes, 2026-11-24)."""
    return int(code[2:])


def code_table() -> List[Dict[str, str]]:
    """Every registered code with its severity, slug, meaning and fix, in code order."""
    return [{"code": c, "severity": severity(c), "slug": slug(c), "meaning": CODES[c][2], "fix": fix(c)}
            for c in sorted(CODES, key=_code_number)]


def code_rows(codes: Optional[List[str]] = None, prefix: Optional[str] = None, search: Optional[str] = None,
              full: bool = False) -> Dict[str, Any]:
    """`truestar codes`: the code table, filtered, compact unless ``full``.

    Args:
        codes: exact codes to list (any spelling ``codes.normalize`` takes); None lists all.
        prefix: keep codes that start with it (``TS2`` or ``ts2``).
        search: keep codes whose slug, meaning or fix contains it, case ignored.
        full: every field (meaning and fix); otherwise code, severity and slug.

    Returns:
        ``{"codes": rows}``, plus ``unknown`` codes and, when compact, how to get the rest.
    """
    from .codes import normalize

    rows = code_table()
    unknown: List[str] = []
    if codes:
        want = []
        for c in codes:
            n = normalize(c)
            (want if n in CODES else unknown).append(n if n in CODES else c)
        rows = [r for r in rows if r["code"] in set(want)]
    if prefix:
        p = prefix.strip().upper()
        p = p if p.startswith("TS") else "TS" + p
        rows = [r for r in rows if r["code"].startswith(p)]
    if search:
        s = search.lower()
        rows = [r for r in rows if s in r["slug"] or s in r["meaning"].lower() or s in r["fix"].lower()]
    if not full:
        rows = [{"code": r["code"], "severity": r["severity"], "slug": r["slug"]} for r in rows]
    doc: Dict[str, Any] = {"codes": rows}
    if unknown:
        doc["unknown"] = unknown
    if not full:
        doc["more"] = "truestar explain CODE for meaning and fix; truestar codes --full for every field"
    return doc


def dumps_rows(doc: Dict[str, Any]) -> str:
    """JSON with each row of ``doc["codes"]`` on one line: short and still one parseable document."""
    head = {k: v for k, v in doc.items() if k != "codes"}
    rows = ",\n".join("    " + json.dumps(r, allow_nan=False) for r in doc["codes"])
    tail = "".join(f',\n  {json.dumps(k)}: {json.dumps(v, allow_nan=False)}' for k, v in head.items())
    return "{\n  \"codes\": [" + ("\n" + rows + "\n  " if rows else "") + "]" + tail + "\n}"
