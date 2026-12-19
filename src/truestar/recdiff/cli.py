"""Command line for `truestar record` and `truestar diff` (wired into truestar.cli).

Exit codes. record: 0 written, 2 usage error (model file, backend, size limit).
diff: 0 identical, noise or precision change (precision is 1 with --strict), 1 divergent or not
comparable, 2 usage error (bad recording, missing model, missing backend).
splice: 0 the unspliced run matches run A, 1 a culprit was found, 2 usage error.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sys

from .._commands import REPRO_DIR
from ..outflags import add_json_out as _add_json_out

EXIT_OK, EXIT_DIVERGENT, EXIT_USAGE = 0, 1, 2


def add_parsers(sub) -> None:
    """Register the ``record`` and ``diff`` subcommands on an argparse subparsers object.

    Args:
        sub: the object ``add_subparsers`` returned.
    """
    r = sub.add_parser("record", help="run a model and record every module call to a .tsrec file")
    r.add_argument("model", help="python file defining get_model() and get_inputs()")
    r.add_argument("-o", "--output", required=True, help="recording path, e.g. run.tsrec")
    r.add_argument("--backend", default="auto",
                   help="cpu, cuda, mps, xpu (default auto: the first accelerator, else cpu)")
    r.add_argument("--outputs-only", action="store_true",
                   help="store only module outputs and input hashes (much smaller)")
    r.add_argument("--ops", default="none",
                   help="trace ATen ops: none (default), all, or comma separated module names")
    r.add_argument("--max-mb", type=float, default=1024.0, help="size limit in MiB (default 1024)")
    r.add_argument("--format", choices=("text", "agent"), default="text",
                   help="text: a report for people; agent: one JSON document on stdout (docs/AGENT_INTERFACE.md)")

    d = sub.add_parser("diff", help="compare a recording with another one or with this environment")
    d.add_argument("recorded", help="recording from the old environment")
    d.add_argument("current", nargs="?", help="recording from the new environment")
    d.add_argument("--replay", action="store_true",
                   help="replay the recording here, every module alone with its recorded inputs")
    d.add_argument("--model", help="model file for --replay (default: the file named in the recording)")
    d.add_argument("--backend", help="replay on this backend (default: the recorded device)")
    d.add_argument("--no-exact", action="store_true",
                   help="skip the float64 calibration in replay (faster, dtype bands only)")
    d.add_argument("--repro-dir", default=REPRO_DIR, help="where to write the op repro")
    d.add_argument("--no-repro", action="store_true", help="do not write an op repro")
    d.add_argument("--strict", action="store_true", help="exit 1 on precision changes too")
    _add_json_out(d, help="also write the full report as JSON here")
    d.add_argument("--top", type=int, default=8, help="changed modules to list")
    d.add_argument("--format", choices=("text", "json", "agent"), default="text",
                   help="text: a report for people; json: the report as JSON; agent: one JSON document")

    s = sub.add_parser("splice", help="splice bisection: splice run A's layer outputs into a run "
                                      "here to find the first layer that diverges on its own")
    s.add_argument("recorded", help="run A: the recording to splice activations from")
    s.add_argument("current", nargs="?", help="run B's recording (optional): its device is the "
                                              "default and its output is checked here")
    s.add_argument("--model", help="model file (default: the file named in the recording)")
    s.add_argument("--backend", help="run B's backend here (default: run B's, else run A's "
                                     "recorded device)")
    s.add_argument("--layers", help="a ModuleList or Sequential name, or comma separated module "
                                    "names (default: the longest ModuleList or Sequential)")
    s.add_argument("--exact", action="store_true",
                   help="compare bits instead of the dtype noise band (same bits builds)")
    s.add_argument("--repro-dir", default=REPRO_DIR, help="where to write the one op repro")
    s.add_argument("--no-repro", action="store_true", help="do not write a one op repro")
    _add_json_out(s, help="also write the full report as JSON here")
    s.add_argument("--format", choices=("text", "json", "agent"), default="text",
                   help="text: a report for people; json: the report as JSON; agent: one JSON document")


def _device_for(name: str) -> str:
    from ..backends import available_backends, resolve_backends

    if name == "auto":
        accel = [b for b in available_backends() if b.name != "cpu"]
        return accel[0].device if accel else "cpu"
    chosen, _ = resolve_backends([name])
    return chosen[0].device


def _emit_error(a, command: str, code: str, message: str, **extra) -> int:
    if a.format == "agent":
        from ..agent import dumps, error_to_agent

        doc = error_to_agent(code, message, getattr(a, "model", None), **extra)
        doc["command"] = command
        print(dumps(doc))
    else:
        print(f"error [{code}]: {message}", file=sys.stderr)
    return EXIT_USAGE


def run_record(a) -> int:
    """Run ``truestar record``: run the model and write every module call to a recording.

    Args:
        a: the parsed arguments.

    Returns:
        0 when written, 2 for a usage error (TS020 model file, TS001 backend, TS070 a recording over
        its size limit, TS021 a bad argument).
    """
    from ..backends import BackendUnavailable, available_backends
    from ..cli import ModelFileError, _load
    from .record import RecordTooLarge, record

    agent = a.format == "agent"
    quiet = contextlib.redirect_stdout(sys.stderr) if agent else contextlib.nullcontext()
    failure = None
    ops = a.ops if a.ops in ("none", "all") else [s.strip() for s in a.ops.split(",") if s.strip()]
    with quiet:
        try:
            device = _device_for(a.backend)
            model, inputs, kwargs = _load(a.model)
            rec = record(model, inputs, kwargs, device=device, outputs_only=a.outputs_only,
                         ops=ops, max_bytes=int(a.max_mb * 2**20),
                         model_name=os.path.splitext(os.path.basename(a.model))[0],
                         model_file=a.model)
            rec.save(a.output)
        except ModelFileError as exc:
            failure = ("TS020", str(exc), {})
        except BackendUnavailable as exc:
            failure = ("TS001", str(exc), {"available": [x.name for x in available_backends()]})
        except RecordTooLarge as exc:
            failure = ("TS070", str(exc), {})
        except ValueError as exc:
            failure = ("TS021", str(exc), {})
    if failure is not None:
        return _emit_error(a, "record", failure[0], failure[1], **failure[2])
    digest = hashlib.sha256(rec.raw).hexdigest()
    info = {"path": os.path.abspath(a.output), "bytes": len(rec.raw), "sha256": digest,
            "device": rec.device, "mode": rec.header["mode"], "calls": len(rec.calls),
            "ops_traced": len(rec.ops), "ops_truncated": rec.header["ops_truncated"],
            "torch": rec.env.get("torch"), "cudnn": rec.env.get("cudnn"),
            "gpu": rec.env.get("gpu.name"), "nonfinite": rec.nonfinite}
    from .provenance import describe

    origin = describe(rec.nonfinite)
    if agent:
        from ..agent import _envelope, dumps
        from ..codes import Issue

        doc = _envelope("ok", EXIT_OK)
        doc["command"] = "record"
        issues = [] if origin is None else [Issue("TS2114", origin).as_dict()]
        doc.update({"recording": info, "env": rec.env,
                    "codes": [i["code"] for i in issues], "issues": issues,
                    "next_actions": [{
                        "kind": "diff_after_upgrade",
                        "description": "After changing torch, CUDA, cuDNN, Triton or the driver, "
                                       "replay this recording to find what changed.",
                        "command": f'truestar diff "{info["path"]}" --replay --format agent'}]})
        print(dumps(doc))
    else:
        print(f"recorded {info['calls']} module calls"
              + (f" and {info['ops_traced']} ops" if info["ops_traced"] else "")
              + f" on {info['device']} ({info['mode']}) to {info['path']}, "
              f"{info['bytes'] / 1024:.1f} KiB, sha256 {digest[:16]}")
        print(f"environment: torch {info['torch']}, cuDNN {info['cudnn']}, GPU {info['gpu']}")
        if origin is not None:
            print(f"[TS2114] NaN/Inf origin: {origin}")
    return EXIT_OK


def run_diff(a) -> int:
    """Run ``truestar diff``: compare a recording with another one or with a replay here.

    Args:
        a: the parsed arguments.

    Returns:
        The report's exit code (0 identical, noise or explained; 1 a divergent change), or 2 for a
        usage error (TS065 unreadable recording, TS020 model file, TS001 backend, TS021 replay).
    """
    from ..backends import BackendUnavailable, available_backends
    from ..cli import ModelFileError, _load
    from .diff import ReplayError, diff_recordings, diff_replay
    from .record import load
    from .store import RecordError

    agent = a.format == "agent"
    quiet = contextlib.redirect_stdout(sys.stderr) if agent else contextlib.nullcontext()
    if a.current and a.replay:
        return _emit_error(a, "diff", "TS021", "give either a second recording or --replay, "
                                               "not both")
    if not a.current and not a.replay:
        return _emit_error(a, "diff", "TS021", "give a second recording, or --replay to compare "
                                               "with this environment")
    failure = None
    model_file = None
    with quiet:
        try:
            rec_a = load(a.recorded)
            if a.current:
                rep = diff_recordings(rec_a, load(a.current))
            else:
                model_file = a.model or rec_a.header["model"].get("file")
                if not model_file:
                    raise ModelFileError("the recording names no model file; pass --model")
                model, _, _ = _load(model_file)
                device = _device_for(a.backend) if a.backend else None
                rep = diff_replay(rec_a, model, device=device, exact=not a.no_exact,
                                  repro_dir=None if a.no_repro else a.repro_dir)
        except RecordError as exc:
            failure = ("TS065", str(exc), {})
        except ModelFileError as exc:
            failure = ("TS020", str(exc), {})
        except BackendUnavailable as exc:
            failure = ("TS001", str(exc), {"available": [x.name for x in available_backends()]})
        except ReplayError as exc:
            failure = ("TS021", str(exc), {})
    if failure is not None:
        return _emit_error(a, "diff", failure[0], failure[1], **failure[2])
    code = rep.exit_code(a.strict)
    if agent:
        from ..agent import dumps

        doc = rep.to_agent(os.path.abspath(a.recorded),
                           os.path.abspath(model_file) if model_file else None, a.strict)
        print(dumps(doc))
    elif a.format == "json":
        print(rep.to_json())
    else:
        print(rep.to_text(top=a.top))
    if a.json_path:
        with open(a.json_path, "w", encoding="utf-8") as f:
            f.write(rep.to_json())
    return code


def run_splice(a) -> int:
    """`truestar splice`: exit 0 match, 1 a culprit, 2 usage error.

    Args:
        a: the parsed command line arguments.
    """
    from ..backends import BackendUnavailable, available_backends
    from ..cli import ModelFileError, _load
    from .record import load
    from .splice import SpliceError, splice_bisect
    from .store import RecordError

    agent = a.format == "agent"
    quiet = contextlib.redirect_stdout(sys.stderr) if agent else contextlib.nullcontext()
    failure = None
    model_file = None
    with quiet:
        try:
            rec_a = load(a.recorded)
            rec_b = load(a.current) if a.current else None
            model_file = (a.model or (rec_b.header["model"].get("file") if rec_b else None)
                          or rec_a.header["model"].get("file"))
            if not model_file:
                raise ModelFileError("the recording names no model file; pass --model")
            model, _, _ = _load(model_file)
            device = _device_for(a.backend) if a.backend else None
            rep = splice_bisect(rec_a, model, device=device, layers=a.layers, exact=a.exact,
                                b=rec_b, repro_dir=None if a.no_repro else a.repro_dir)
        except RecordError as exc:
            failure = ("TS065", str(exc), {})
        except ModelFileError as exc:
            failure = ("TS020", str(exc), {})
        except BackendUnavailable as exc:
            failure = ("TS001", str(exc), {"available": [x.name for x in available_backends()]})
        except SpliceError as exc:
            extra = ({"available": [x.name for x in available_backends()]}
                     if exc.code == "TS001" else {})
            failure = (exc.code, str(exc), extra)
    if failure is not None:
        return _emit_error(a, "splice", failure[0], failure[1], **failure[2])
    if agent:
        from ..agent import dumps

        print(dumps(rep.to_agent(model_file)))
    elif a.format == "json":
        print(rep.to_json())
    else:
        print(rep.to_text())
    if a.json_path:
        with open(a.json_path, "w", encoding="utf-8") as f:
            f.write(rep.to_json())
    return rep.exit_code()
