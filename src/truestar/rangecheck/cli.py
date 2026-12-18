"""`truestar range model.py --target fp16`: the command line side of truestar.rangecheck.

The model file is the one `truestar check` takes (get_model, get_inputs, optional get_kwargs is not
supported here), plus an optional get_calibration() returning a list of more forward argument tuples
with the same shapes. Exit codes: 0 every value fits and the target run matches its twin, 1 a finding
(overflow, near overflow, underflow, precision loss), also when a remedy was verified, 2 usage error.
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
from ..outflags import add_json_out as _add_json_out

EXIT_USAGE = 2


# kept here (not imported from .formats) so building the parser does not import torch;
# tests/test_rangecheck.py checks it equals sorted(formats.TARGETS)
TARGET_NAMES = ("ane", "bf16", "fp16", "fp8-e4m3", "fp8-e5m2", "webgpu-f16")
# ``fp8`` is the float8 most inference stacks store activations and weights in (e4m3, max 448); the
# report names the target it resolved to, so the choice is visible. e5m2 is asked for by its name.
TARGET_ALIASES = {"fp8": "fp8-e4m3"}


def add_parser(sub) -> None:
    """Register the ``range`` subcommand and its options on an argparse subparsers object.

    Args:
        sub: the object ``add_subparsers`` returned.
    """
    r = sub.add_parser("range", help="predict low precision overflow and underflow before deployment, "
                                     "with a verified remedy")
    r.add_argument("model", help="python file defining get_model() and get_inputs()")
    r.add_argument("--target", default="fp16", choices=TARGET_NAMES + tuple(TARGET_ALIASES),
                   help="fp16, bf16, fp8-e4m3, fp8-e5m2 (fp8 is fp8-e4m3), ane (fp16, NaN to infinity), "
                        "webgpu-f16 (fp16, decomposed norms)")
    r.add_argument("--headroom", type=float, default=1.0,
                   help="bits of margin a value must keep below the format's maximum (default 1)")
    r.add_argument("--no-remedy", action="store_true", help="report sites only, do not try remedies")
    r.add_argument("--top", type=int, default=12, help="sites to list in the text report")
    r.add_argument("--declare", metavar="RANGES.json",
                   help="prove no overflow for every input in these declared ranges (truestar.input_ranges JSON, "
                        "docs/VERIFIER_BOUNDS.md) instead of measuring calibration inputs")
    _add_json_out(r, help="also write the agent JSON here")
    r.add_argument("--format", choices=("text", "agent"), default="text",
                   help="text: a report for people; agent: one JSON document on stdout (docs/AGENT_INTERFACE.md)")


def run(a) -> int:
    """Run ``truestar range``: predict overflow and underflow in a low precision target and try remedies.

    Args:
        a: the parsed arguments.

    Returns:
        0 when every value fits, 1 for a finding, 2 for a usage error (TS020 for the model file, TS021
        when the analysis cannot run).
    """
    from ..agent import dumps, error_to_agent
    from ..cli import ModelFileError, _load
    from .output import exit_code

    agent = a.format == "agent"
    a.target = TARGET_ALIASES.get(a.target, a.target)

    def fail(code: str, msg: str) -> int:
        if agent:
            doc = error_to_agent(code, msg, a.model)
            doc["command"] = "range"
            print(dumps(doc))
        else:
            print(f"error [{code}]: {msg}", file=sys.stderr)
        return EXIT_USAGE

    quiet = contextlib.redirect_stdout(sys.stderr) if agent else contextlib.nullcontext()
    with quiet:
        try:
            model, inputs, kwargs = _load(a.model)
        except ModelFileError as exc:
            failure = ("TS020", str(exc))
        else:
            failure = None
        if failure is None and kwargs:
            failure = ("TS021", "truestar range takes positional tensor inputs only; get_kwargs() is "
                                "not supported")
        declared = failure is None and bool(getattr(a, "declare", None))
        if failure is None and not declared:
            calib = None
            for m in list(sys.modules.values()):
                f = getattr(m, "__file__", None)
                if f and os.path.abspath(f) == os.path.abspath(a.model) and hasattr(m, "get_calibration"):
                    calib = m.get_calibration()
            from .analysis import range_check

            try:
                rep = range_check(model, inputs, target=a.target, headroom_bits=a.headroom,
                                  calibration=calib, remedies=not a.no_remedy,
                                  model_name=os.path.splitext(os.path.basename(a.model))[0])
            except Exception as exc:  # import or shape errors name the op and line themselves
                failure = ("TS021", f"{type(exc).__name__}: {exc}")
    if failure is not None:
        return fail(*failure)
    if declared:
        return _run_declared(a, model, inputs, fail)
    doc = rep.to_agent(a.model)
    if agent:
        print(dumps(doc))
    else:
        print(rep.to_text(top=a.top))
    if a.json_path:
        with open(a.json_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(doc, indent=2, allow_nan=False))
    return exit_code(rep.status)


def _run_declared(a, model, inputs, fail) -> int:
    """``truestar range --declare``: exit 0 proved, 1 refused (TS2140, TS2141), 2 usage (TS2142)."""
    from .. import __version__
    from ..agent import SCHEMA_VERSION, _torch_version, dumps
    from ..codes import Issue
    from .declared import DeclarationError, load_declaration, prove_no_overflow

    try:
        decl = load_declaration(a.declare)
    except DeclarationError as exc:
        return fail("TS2142", str(exc).split("] ", 1)[-1])
    agent = a.format == "agent"
    quiet = contextlib.redirect_stdout(sys.stderr) if agent else contextlib.nullcontext()
    with quiet:
        try:
            res = prove_no_overflow(model, inputs, decl, target=a.target)
        except DeclarationError as exc:
            return fail("TS2142", str(exc).split("] ", 1)[-1])
        except Exception as exc:  # import errors name the op and line themselves
            return fail("TS021", f"{type(exc).__name__}: {exc}")
    code = 0 if res.status == "proved" else 1
    doc = {"schema_version": SCHEMA_VERSION, "tool": "truestar", "command": "range --declare",
           "truestar_version": __version__, "torch_version": _torch_version(),
           "status": "ok" if code == 0 else "finding", "exit_code": code,
           "model": {"file": os.path.abspath(a.model)}, "proof": res.as_dict(),
           "codes": [res.code] if res.code else [],
           "issues": [Issue(res.code, res.message).as_dict()] if res.code else [],
           "next_actions": ([] if code == 0 else
                            [{"kind": "fix", "description": "Narrow the declared range, keep the named op in float32 "
                              "or rescale its input; see docs/VERIFIER_BOUNDS.md.",
                              "command": f"truestar range {a.model} --target {a.target} --format agent"}])}
    if agent:
        print(dumps(doc))
    else:
        print(f"{res.target}: {res.message}")
        print(f"scope: {res.scope}")
    if a.json_path:
        with open(a.json_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(doc, indent=2, allow_nan=False))
    return code
